/*
 * Copyright (C) 2026 boostedwarr
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <d3d12.h>
#include <dxgi1_2.h>
#include <Windows.h>
#include <wrl/client.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "../physx_bridge/bridge_protocol.h"
#include "./ptx_lifter.hpp"

// Host side of the PhysX bridge. Runs the batches of CUDA work that the add-on records for PhysXCore.dll on a D3D12
// device.
// The kernels are PhysXCore's own PTX, lifted to 64-bit addressing and created through NVAPI's cubin shader extension.
// One buffer mirrors PhysX's device memory.
// Each batch is one COPY-queue upload, one compute list with every step in the add-on's call order, and one COPY-queue
// readback. The list has a UAV barrier before and after each launch, and between transfers whose byte ranges conflict.
// Texture slots are stored on the CPU. The slot table is written in one copy before launching a kernel that reads it.
namespace batmanac::physx_bridge {

namespace internal {

// NVAPI functions are obtained through nvapi_QueryInterface, with the function ids from NVIDIA's public
// nvapi_interface.h.
using NvStatus = int;
using NvShader = void*;
using NvQueryInterfaceFunction = void*(__cdecl*)(unsigned int);
using NvInitializeFunction = NvStatus(__cdecl*)();
using NvGetErrorMessageFunction = NvStatus(__cdecl*)(NvStatus, char*);
using NvCreateCubinShaderExFunction = NvStatus(__cdecl*)(ID3D12Device*, const void*, std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t, const char*, NvShader*);
using NvLaunchCubinShaderFunction = NvStatus(__cdecl*)(ID3D12GraphicsCommandList*, NvShader, std::uint32_t, std::uint32_t, std::uint32_t, const void*, std::uint32_t);
using NvDestroyCubinShaderFunction = NvStatus(__cdecl*)(ID3D12Device*, NvShader);
inline constexpr unsigned int NVAPI_INITIALIZE = 0x0150E828u;
inline constexpr unsigned int NVAPI_GET_ERROR_MESSAGE = 0x6C2D048Cu;
inline constexpr unsigned int NVAPI_D3D12_CREATE_CUBIN_COMPUTE_SHADER_EX = 0x3151211Bu;
inline constexpr unsigned int NVAPI_D3D12_LAUNCH_CUBIN_SHADER = 0x5C52BB86u;
inline constexpr unsigned int NVAPI_D3D12_DESTROY_CUBIN_COMPUTE_SHADER = 0x7FB785BAu;

// Byte copies and fills for the steps between kernels. The loops use a grid stride, so any count runs on a capped grid.
// The 16-byte copy and the 4-byte fill take their counts in units of 16 and 4 bytes.
inline constexpr std::string_view TRANSFER_KERNELS_PTX = R"(.version 4.1
.target sm_52
.address_size 64

.visible .entry bridge_copy_1(.param .u64 copy1_dst, .param .u64 copy1_src, .param .u64 copy1_count)
{
  .reg .pred %p<2>;
  .reg .b32 %r<6>;
  .reg .b64 %rd<9>;
  ld.param.u64 %rd1, [copy1_dst];
  ld.param.u64 %rd2, [copy1_src];
  ld.param.u64 %rd3, [copy1_count];
  mov.u32 %r1, %ctaid.x;
  mov.u32 %r2, %ntid.x;
  mov.u32 %r3, %tid.x;
  mov.u32 %r4, %nctaid.x;
  mul.wide.u32 %rd4, %r1, %r2;
  cvt.u64.u32 %rd5, %r3;
  add.s64 %rd4, %rd4, %rd5;
  mul.wide.u32 %rd6, %r4, %r2;
  setp.ge.u64 %p1, %rd4, %rd3;
  @%p1 bra COPY1_DONE;
COPY1_LOOP:
  add.s64 %rd7, %rd2, %rd4;
  ld.global.u8 %r5, [%rd7];
  add.s64 %rd8, %rd1, %rd4;
  st.global.u8 [%rd8], %r5;
  add.s64 %rd4, %rd4, %rd6;
  setp.lt.u64 %p1, %rd4, %rd3;
  @%p1 bra COPY1_LOOP;
COPY1_DONE:
  ret;
}

.visible .entry bridge_copy_16(.param .u64 copy16_dst, .param .u64 copy16_src, .param .u64 copy16_count)
{
  .reg .pred %p<2>;
  .reg .b32 %r<9>;
  .reg .b64 %rd<10>;
  ld.param.u64 %rd1, [copy16_dst];
  ld.param.u64 %rd2, [copy16_src];
  ld.param.u64 %rd3, [copy16_count];
  mov.u32 %r1, %ctaid.x;
  mov.u32 %r2, %ntid.x;
  mov.u32 %r3, %tid.x;
  mov.u32 %r4, %nctaid.x;
  mul.wide.u32 %rd4, %r1, %r2;
  cvt.u64.u32 %rd5, %r3;
  add.s64 %rd4, %rd4, %rd5;
  mul.wide.u32 %rd6, %r4, %r2;
  setp.ge.u64 %p1, %rd4, %rd3;
  @%p1 bra COPY16_DONE;
COPY16_LOOP:
  shl.b64 %rd9, %rd4, 4;
  add.s64 %rd7, %rd2, %rd9;
  ld.global.v4.u32 {%r5, %r6, %r7, %r8}, [%rd7];
  add.s64 %rd8, %rd1, %rd9;
  st.global.v4.u32 [%rd8], {%r5, %r6, %r7, %r8};
  add.s64 %rd4, %rd4, %rd6;
  setp.lt.u64 %p1, %rd4, %rd3;
  @%p1 bra COPY16_LOOP;
COPY16_DONE:
  ret;
}

.visible .entry bridge_fill_1(.param .u64 fill1_dst, .param .u32 fill1_value, .param .u64 fill1_count)
{
  .reg .pred %p<2>;
  .reg .b32 %r<6>;
  .reg .b64 %rd<8>;
  ld.param.u64 %rd1, [fill1_dst];
  ld.param.u32 %r5, [fill1_value];
  ld.param.u64 %rd3, [fill1_count];
  mov.u32 %r1, %ctaid.x;
  mov.u32 %r2, %ntid.x;
  mov.u32 %r3, %tid.x;
  mov.u32 %r4, %nctaid.x;
  mul.wide.u32 %rd4, %r1, %r2;
  cvt.u64.u32 %rd5, %r3;
  add.s64 %rd4, %rd4, %rd5;
  mul.wide.u32 %rd6, %r4, %r2;
  setp.ge.u64 %p1, %rd4, %rd3;
  @%p1 bra FILL1_DONE;
FILL1_LOOP:
  add.s64 %rd7, %rd1, %rd4;
  st.global.u8 [%rd7], %r5;
  add.s64 %rd4, %rd4, %rd6;
  setp.lt.u64 %p1, %rd4, %rd3;
  @%p1 bra FILL1_LOOP;
FILL1_DONE:
  ret;
}

.visible .entry bridge_fill_4(.param .u64 fill4_dst, .param .u32 fill4_value, .param .u64 fill4_count)
{
  .reg .pred %p<2>;
  .reg .b32 %r<6>;
  .reg .b64 %rd<9>;
  ld.param.u64 %rd1, [fill4_dst];
  ld.param.u32 %r5, [fill4_value];
  ld.param.u64 %rd3, [fill4_count];
  mov.u32 %r1, %ctaid.x;
  mov.u32 %r2, %ntid.x;
  mov.u32 %r3, %tid.x;
  mov.u32 %r4, %nctaid.x;
  mul.wide.u32 %rd4, %r1, %r2;
  cvt.u64.u32 %rd5, %r3;
  add.s64 %rd4, %rd4, %rd5;
  mul.wide.u32 %rd6, %r4, %r2;
  setp.ge.u64 %p1, %rd4, %rd3;
  @%p1 bra FILL4_DONE;
FILL4_LOOP:
  shl.b64 %rd8, %rd4, 2;
  add.s64 %rd7, %rd1, %rd8;
  st.global.u32 [%rd7], %r5;
  add.s64 %rd4, %rd4, %rd6;
  setp.lt.u64 %p1, %rd4, %rd3;
  @%p1 bra FILL4_LOOP;
FILL4_DONE:
  ret;
}
)";

enum class TransferKernel : std::uint8_t {
  COPY_1 = 0u,
  COPY_16 = 1u,
  FILL_1 = 2u,
  FILL_4 = 3u,
};
inline constexpr std::array<const char*, 4> TRANSFER_KERNEL_NAMES = {"bridge_copy_1", "bridge_copy_16", "bridge_fill_1", "bridge_fill_4"};
inline constexpr std::uint32_t TRANSFER_BLOCK_THREADS = 256u;
inline constexpr std::uint32_t TRANSFER_MAX_BLOCKS = 4096u;

// Parameter blocks of the transfer kernels, in the layout their PTX declares.
struct CopyParameters {
  std::uint64_t destination;
  std::uint64_t source;
  std::uint64_t count;
};
struct FillParameters {
  std::uint64_t destination;
  std::uint32_t value;
  std::uint64_t count;
};
static_assert(sizeof(CopyParameters) == 24u && sizeof(FillParameters) == 24u && offsetof(FillParameters, count) == 16u, "the transfer kernels' parameter layout");

// A longer wait for the GPU ends the host.
inline constexpr DWORD GPU_WAIT_MILLISECONDS = 10000u;


}  // namespace internal

// Runs the bridge for the game process `game_process_id` until that process exits. `find_adapter(luid_low, luid_high)`
// returns the adapter with that LUID or null. Returns the process exit code.
template <typename FindAdapter>
[[nodiscard]] static int RunHost(DWORD game_process_id, const std::filesystem::path& host_folder, const FindAdapter& find_adapter) {
  using Microsoft::WRL::ComPtr;
  namespace nv = internal;

  std::ofstream log_file(host_folder / L"renodx-batmanac-physx-host64.log", std::ios::trunc);
  auto log = [&](const std::string& line) {
    log_file << line << '\n';
    log_file.flush();
  };
  log(std::format("PhysX bridge host for process {}", game_process_id));

  using UniqueHandle = std::unique_ptr<void, decltype([](HANDLE handle) { CloseHandle(handle); })>;
  const UniqueHandle game_process(OpenProcess(SYNCHRONIZE, FALSE, game_process_id));
  const UniqueHandle mapping(OpenFileMappingW(FILE_MAP_ALL_ACCESS, FALSE, std::format(L"{}{}", MAPPING_NAME, game_process_id).c_str()));
  const UniqueHandle kick_event(OpenEventW(SYNCHRONIZE, FALSE, std::format(L"{}{}", KICK_EVENT_NAME, game_process_id).c_str()));
  const UniqueHandle done_event(OpenEventW(EVENT_MODIFY_STATE, FALSE, std::format(L"{}{}", DONE_EVENT_NAME, game_process_id).c_str()));
  if (game_process == nullptr || mapping == nullptr || kick_event == nullptr || done_event == nullptr) {
    log(std::format("cannot open the game's objects (error {})", GetLastError()));
    return 1;
  }
  const std::unique_ptr<std::byte, decltype([](std::byte* view) { UnmapViewOfFile(view); })> shared_view(
      static_cast<std::byte*>(MapViewOfFile(mapping.get(), FILE_MAP_ALL_ACCESS, 0u, 0u, MAPPING_BYTES)));
  std::byte* shared = shared_view.get();
  auto* header = reinterpret_cast<SharedHeader*>(shared);
  if (shared == nullptr || header->protocol_version != PROTOCOL_VERSION) {
    log("shared block missing or from another version");
    return 1;
  }
  const auto* commands = reinterpret_cast<const Command*>(shared + COMMANDS_OFFSET);
  const std::byte* upload_arena = shared + UPLOAD_ARENA_OFFSET;
  std::byte* download_arena = shared + DOWNLOAD_ARENA_OFFSET;
  std::atomic_ref<std::uint32_t> kicked_batches(header->kicked_batches);
  std::atomic_ref<std::uint32_t> completed_batches(header->completed_batches);
  std::atomic_ref<HostState> host_state(header->host_state);
  // Wakes the add-on with the failure reason. Its next wait ends the game, because the add-on's memory is stale after
  // the cutover.
  auto fail = [&](const std::string& reason, std::int32_t error) {
    log(std::format("{} (0x{:08X})", reason, static_cast<std::uint32_t>(error)));
    const std::size_t length = (std::min)(reason.size(), sizeof(header->host_status) - 1u);
    std::memcpy(header->host_status, reason.data(), length);
    header->host_status[length] = '\0';
    header->host_error = error;
    host_state.store(HostState::FAILED, std::memory_order_release);
    SetEvent(done_event.get());
    return 1;
  };

  // Read PhysXCore's registrations from the registration arena.
  // - Each module's PTX comes from its fatbin container (the PTX entry, LZ4-compressed when flag 0x2000 is set) and
  //   gets a 64-bit FNV-1a hash.
  // - The kernels, texture references and variables are stored by name.
  struct Symbol {
    std::uint32_t module;
    std::string name;
    std::uint32_t device_address;
  };
  std::vector<std::string> modules;
  std::vector<std::uint64_t> module_hashes;
  std::vector<Symbol> kernels;
  std::vector<Symbol> textures;
  std::vector<Symbol> variables;
  {
    const std::byte* arena = shared + REGISTRATION_ARENA_OFFSET;
    if (header->registration_count > REGISTRATION_ARENA_BYTES / sizeof(Registration)) {
      return fail(std::format("{} registrations do not fit the registration arena", header->registration_count), 0);
    }
    const auto* records = reinterpret_cast<const Registration*>(arena);
    for (std::uint32_t index = 0u; index < header->registration_count; ++index) {
      const Registration& record = records[index];
      if (record.data_offset > REGISTRATION_ARENA_BYTES || record.data_bytes > REGISTRATION_ARENA_BYTES - record.data_offset) {
        return fail(std::format("registration {} lies outside the registration arena", index), 0);
      }
      const std::byte* data = arena + record.data_offset;
      if (record.kind != RegistrationKind::MODULE) {
        if (record.module >= modules.size()) return fail(std::format("registration {} names module {} of {}", index, record.module, modules.size()), 0);
        Symbol symbol = {.module = record.module, .name = std::string(reinterpret_cast<const char*>(data), record.data_bytes), .device_address = record.device_address};
        switch (record.kind) {
          case RegistrationKind::KERNEL:
            kernels.push_back(std::move(symbol));
            break;
          case RegistrationKind::TEXTURE:
            textures.push_back(std::move(symbol));
            break;
          case RegistrationKind::VARIABLE:
            variables.push_back(std::move(symbol));
            break;
          case RegistrationKind::MODULE:
            break;
        }
        continue;
      }
      auto read = [&](std::size_t offset, auto* value) {
        if (offset + sizeof(*value) > record.data_bytes) return false;
        std::memcpy(value, data + offset, sizeof(*value));
        return true;
      };
      constexpr std::uint32_t FATBIN_CONTAINER_MAGIC = 0xBA55ED50u;
      std::uint32_t magic = 0u;
      std::uint16_t container_header_size = 0u;
      std::uint64_t container_size = 0u;
      if (!read(0u, &magic) || !read(6u, &container_header_size) || !read(8u, &container_size) || magic != FATBIN_CONTAINER_MAGIC) {
        return fail(std::format("PhysXCore.dll fatbin module {} is not a fatbin container", modules.size()), 0);
      }
      std::size_t entry = container_header_size;
      const std::size_t container_end = static_cast<std::size_t>((std::min<std::uint64_t>)(container_header_size + container_size, record.data_bytes));
      const auto* image = reinterpret_cast<const char*>(data);
      std::string ptx;
      while (entry + 64u <= container_end) {
        std::uint16_t kind = 0u;
        std::uint32_t entry_header_size = 0u;
        std::uint64_t entry_size = 0u;
        std::uint32_t compressed_size = 0u;
        std::uint64_t flags = 0u;
        std::uint64_t decoded_size = 0u;
        read(entry, &kind);
        read(entry + 4u, &entry_header_size);
        read(entry + 8u, &entry_size);
        read(entry + 16u, &compressed_size);
        read(entry + 40u, &flags);
        read(entry + 56u, &decoded_size);
        // Every entry must move the cursor forward and stay inside the container.
        if (entry_header_size < 64u || entry_header_size > container_end - entry || entry_size > container_end - entry - entry_header_size || compressed_size > entry_size) {
          return fail(std::format("PhysXCore.dll fatbin module {}: malformed entry at byte {}", modules.size(), entry), 0);
        }
        const std::size_t payload = entry + entry_header_size;
        constexpr std::uint16_t PTX_ENTRY = 1u;
        constexpr std::uint64_t LZ4_COMPRESSED = 0x2000u;
        if (kind == PTX_ENTRY && (flags & LZ4_COMPRESSED) == 0u && payload + entry_size <= container_end) {
          ptx.assign(image + payload, static_cast<std::size_t>(entry_size));
        } else if (kind == PTX_ENTRY && payload + compressed_size <= container_end) {
          // Decode the LZ4 block format: a literal run, then a match copied from earlier output, until the input or
          // output ends.
          const auto* source = reinterpret_cast<const std::uint8_t*>(image + payload);
          ptx.clear();
          std::size_t position = 0u;
          bool corrupt = false;
          auto read_length = [&](std::size_t length) {
            for (std::uint8_t more = 255u; more == 255u && position < compressed_size;) {
              more = source[position++];
              length += more;
            }
            return length;
          };
          while (position < compressed_size && ptx.size() < decoded_size && !corrupt) {
            const std::uint8_t token = source[position++];
            const std::size_t literals = ((token >> 4u) == 15u ? read_length(15u) : token >> 4u);
            if (position + literals > compressed_size) {
              corrupt = true;
              break;
            }
            ptx.append(reinterpret_cast<const char*>(source + position), literals);
            position += literals;
            if (position >= compressed_size || ptx.size() >= decoded_size) break;
            if (position + 2u > compressed_size) {
              corrupt = true;
              break;
            }
            const std::size_t distance = source[position] | (std::size_t{source[position + 1u]} << 8u);
            position += 2u;
            const std::size_t match_length = ((token & 15u) == 15u ? read_length(15u) : token & 15u) + 4u;
            if (distance == 0u || distance > ptx.size()) {
              corrupt = true;
              break;
            }
            for (std::size_t copied = 0u, start = ptx.size() - distance; copied < match_length; ++copied) {
              ptx.push_back(ptx[start + copied]);
            }
          }
          if (corrupt || ptx.size() != decoded_size) {
            return fail(std::format("PhysXCore.dll fatbin module {}: corrupt LZ4 data ({} of {} bytes decoded)", modules.size(), ptx.size(), decoded_size), 0);
          }
        }
        entry = payload + entry_size;
      }
      if (ptx.empty()) {
        return fail(std::format("PhysXCore.dll fatbin module {} has no PTX", modules.size()), 0);
      }
      ptx.resize(std::strlen(ptx.c_str()));
      std::uint64_t hash = 0xCBF29CE484222325u;
      for (const char character : ptx) {
        hash = (hash ^ static_cast<std::uint8_t>(character)) * 0x100000001B3u;
      }
      module_hashes.push_back(hash);
      modules.push_back(std::move(ptx));
    }
  }
  log(std::format("{} modules, {} kernels, {} texture references and {} variables registered", modules.size(), kernels.size(), textures.size(), variables.size()));

  IDXGIAdapter1* adapter = find_adapter(header->adapter_luid_low, header->adapter_luid_high);
  if (adapter == nullptr) return fail("PhysX's CUDA adapter was not found", 0);
  static HMODULE d3d12 = LoadLibraryExW(L"d3d12.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
  auto* create_device = (d3d12 != nullptr ? reinterpret_cast<PFN_D3D12_CREATE_DEVICE>(GetProcAddress(d3d12, "D3D12CreateDevice")) : nullptr);
  ComPtr<ID3D12Device> device;
  const HRESULT device_result = (create_device != nullptr ? create_device(adapter, D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&device)) : E_NOINTERFACE);
  adapter->Release();
  if (FAILED(device_result)) return fail("cannot create the D3D12 device", device_result);

  HMODULE nvapi = LoadLibraryExW(L"nvapi64.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
  auto* query = (nvapi != nullptr ? reinterpret_cast<nv::NvQueryInterfaceFunction>(GetProcAddress(nvapi, "nvapi_QueryInterface")) : nullptr);
  if (query == nullptr) return fail("nvapi64.dll is not available", 0);
  auto* nv_initialize = reinterpret_cast<nv::NvInitializeFunction>(query(nv::NVAPI_INITIALIZE));
  auto* nv_error_message = reinterpret_cast<nv::NvGetErrorMessageFunction>(query(nv::NVAPI_GET_ERROR_MESSAGE));
  auto* create_cubin = reinterpret_cast<nv::NvCreateCubinShaderExFunction>(query(nv::NVAPI_D3D12_CREATE_CUBIN_COMPUTE_SHADER_EX));
  auto* launch_cubin = reinterpret_cast<nv::NvLaunchCubinShaderFunction>(query(nv::NVAPI_D3D12_LAUNCH_CUBIN_SHADER));
  auto* destroy_cubin = reinterpret_cast<nv::NvDestroyCubinShaderFunction>(query(nv::NVAPI_D3D12_DESTROY_CUBIN_COMPUTE_SHADER));
  if (nv_initialize == nullptr || nv_error_message == nullptr || create_cubin == nullptr || launch_cubin == nullptr || destroy_cubin == nullptr) {
    return fail("this driver's NVAPI has no D3D12 cubin shaders", 0);
  }
  auto nv_text = [&](nv::NvStatus status) {
    std::array<char, 64> text = {};
    nv_error_message(status, text.data());
    return std::string(text.data());
  };
  if (const nv::NvStatus status = nv_initialize(); status != 0) return fail(std::format("NvAPI_Initialize: {}", nv_text(status)), status);

  auto create_buffer = [&](D3D12_HEAP_TYPE heap_type, std::uint64_t bytes, ComPtr<ID3D12Resource>* buffer) {
    const D3D12_HEAP_PROPERTIES heap = {.Type = heap_type};
    const D3D12_RESOURCE_DESC desc = {
        .Dimension = D3D12_RESOURCE_DIMENSION_BUFFER,
        .Width = bytes,
        .Height = 1u,
        .DepthOrArraySize = 1u,
        .MipLevels = 1u,
        .SampleDesc = {.Count = 1u},
        .Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        .Flags = (heap_type == D3D12_HEAP_TYPE_DEFAULT ? D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS : D3D12_RESOURCE_FLAG_NONE),
    };
    D3D12_RESOURCE_STATES state = D3D12_RESOURCE_STATE_COMMON;
    if (heap_type == D3D12_HEAP_TYPE_UPLOAD) {
      state = D3D12_RESOURCE_STATE_GENERIC_READ;
    }
    if (heap_type == D3D12_HEAP_TYPE_READBACK) {
      state = D3D12_RESOURCE_STATE_COPY_DEST;
    }
    return device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, nullptr, IID_PPV_ARGS(buffer->ReleaseAndGetAddressOf()));
  };
  // Create the texture slot table first. Its GPU address is written into the lifted PTX, so it must never move.
  ComPtr<ID3D12Resource> texture_table;
  ComPtr<ID3D12Resource> upload_heap;
  ComPtr<ID3D12Resource> upload_staging;
  ComPtr<ID3D12Resource> download_staging;
  ComPtr<ID3D12Resource> readback_heap;
  ComPtr<ID3D12Resource> texture_table_uploads;
  // Create at least one slot, since D3D12 does not allow empty buffers.
  const std::size_t texture_slot_count = (std::max<std::size_t>)(textures.size(), 1u);
  const std::uint64_t texture_table_bytes = texture_slot_count * sizeof(TextureSlot);
  // Room for every table write in one batch. After the first one, each write requires another TEXTURE_SLOT and another
  // launch.
  constexpr std::uint32_t TEXTURE_TABLE_WRITES = COMMAND_CAPACITY / 2u + 1u;
  if (const HRESULT result = create_buffer(D3D12_HEAP_TYPE_DEFAULT, texture_table_bytes, &texture_table); FAILED(result)) {
    return fail("cannot create the texture slot table", result);
  }
  const D3D12_GPU_VIRTUAL_ADDRESS texture_table_address = texture_table->GetGPUVirtualAddress();
  HRESULT buffers_result = create_buffer(D3D12_HEAP_TYPE_UPLOAD, UPLOAD_ARENA_BYTES, &upload_heap);
  if (SUCCEEDED(buffers_result)) {
    buffers_result = create_buffer(D3D12_HEAP_TYPE_DEFAULT, UPLOAD_ARENA_BYTES, &upload_staging);
  }
  if (SUCCEEDED(buffers_result)) {
    buffers_result = create_buffer(D3D12_HEAP_TYPE_DEFAULT, DOWNLOAD_ARENA_BYTES, &download_staging);
  }
  if (SUCCEEDED(buffers_result)) {
    buffers_result = create_buffer(D3D12_HEAP_TYPE_READBACK, DOWNLOAD_ARENA_BYTES, &readback_heap);
  }
  if (SUCCEEDED(buffers_result)) {
    buffers_result = create_buffer(D3D12_HEAP_TYPE_UPLOAD, texture_table_bytes * TEXTURE_TABLE_WRITES, &texture_table_uploads);
  }
  std::byte* upload_mapped = nullptr;
  std::byte* readback_mapped = nullptr;
  std::byte* texture_table_uploads_mapped = nullptr;
  const D3D12_RANGE nothing_read = {};
  if (SUCCEEDED(buffers_result)) {
    buffers_result = upload_heap->Map(0u, &nothing_read, reinterpret_cast<void**>(&upload_mapped));
  }
  if (SUCCEEDED(buffers_result)) {
    buffers_result = readback_heap->Map(0u, nullptr, reinterpret_cast<void**>(&readback_mapped));
  }
  if (SUCCEEDED(buffers_result)) {
    buffers_result = texture_table_uploads->Map(0u, &nothing_read, reinterpret_cast<void**>(&texture_table_uploads_mapped));
  }
  if (FAILED(buffers_result)) return fail("cannot create the staging buffers", buffers_result);


  // Lifts every module with the symbols' device addresses that the add-on read from CUDA. Each texture load path
  // (LaunchVariant) is lifted once, and the coherent one only when a launch first requests it. Returns the first lift
  // error, or an empty string.
  std::array<std::vector<std::string>, 2> lifted;
  // Kernels whose lifted PTX reads the texture slot table.
  std::vector<bool> reads_textures(kernels.size());
  auto lift_modules = [&](LaunchVariant variant) -> std::string {
    std::vector<std::string>& out = lifted[static_cast<std::size_t>(variant)];
    out.resize(modules.size());
    for (std::uint32_t module = 0u; module < modules.size(); ++module) {
      LiftInputs inputs = {.coherent_texture_loads = (variant == LaunchVariant::COHERENT_TEXTURE_LOADS)};
      for (const Symbol& variable : variables) {
        if (variable.module == module) {
          inputs.symbols[variable.name] = variable.device_address;
        }
      }
      for (std::uint32_t texture = 0u; texture < textures.size(); ++texture) {
        if (textures[texture].module == module) {
          inputs.texture_slots[textures[texture].name] = texture_table_address + texture * sizeof(TextureSlot);
        }
      }
      LiftResult result = LiftPtx(modules[module], inputs);
      if (!result.errors.empty()) return std::format("PTX module {}: {} lift errors, first: {}", module, result.errors.size(), result.errors.front());
      for (const std::string& entry : result.texture_entries) {
        for (std::uint32_t kernel = 0u; kernel < kernels.size(); ++kernel) {
          if (kernels[kernel].module == module && entry == kernels[kernel].name) {
            reads_textures[kernel] = true;
          }
        }
      }
      out[module] = std::move(result.ptx);
    }
    log(std::format("{} PTX modules lifted (texture loads {}); texture slot table at 0x{:X}", out.size(),
                    (variant == LaunchVariant::COHERENT_TEXTURE_LOADS ? "coherent" : "read-only"), texture_table_address));
    return {};
  };
  if (const std::string error = lift_modules(LaunchVariant::READ_ONLY_TEXTURE_LOADS); !error.empty()) return fail(error, 0);

  std::array<nv::NvShader, nv::TRANSFER_KERNEL_NAMES.size()> transfer_shaders = {};
  for (std::size_t kernel = 0u; kernel < transfer_shaders.size(); ++kernel) {
    const nv::NvStatus status = create_cubin(device.Get(), nv::TRANSFER_KERNELS_PTX.data(), static_cast<std::uint32_t>(nv::TRANSFER_KERNELS_PTX.size()), nv::TRANSFER_BLOCK_THREADS, 1u, 1u, 0u,
                                             nv::TRANSFER_KERNEL_NAMES[kernel], &transfer_shaders[kernel]);
    if (status != 0) return fail(std::format("cannot create {}: {}", nv::TRANSFER_KERNEL_NAMES[kernel], nv_text(status)), status);
  }

  // Declare this before the fence, which may hold the event for a pending SetEventOnCompletion until the fence is
  // released.
  const UniqueHandle fence_event(CreateEventW(nullptr, FALSE, FALSE, nullptr));
  if (fence_event == nullptr) return fail("cannot create the queues", HRESULT_FROM_WIN32(GetLastError()));
  ComPtr<ID3D12CommandQueue> compute_queue;
  ComPtr<ID3D12CommandQueue> copy_queue;
  ComPtr<ID3D12CommandAllocator> compute_allocator;
  ComPtr<ID3D12CommandAllocator> copy_allocator;
  // A batch's readback is recorded while its upload, from copy_allocator, may still be running on the copy queue. It
  // therefore needs its own allocator.
  ComPtr<ID3D12CommandAllocator> download_allocator;
  ComPtr<ID3D12GraphicsCommandList> compute_list;
  ComPtr<ID3D12GraphicsCommandList> copy_list;
  ComPtr<ID3D12Fence> fence;
  const D3D12_COMMAND_QUEUE_DESC compute_desc = {.Type = D3D12_COMMAND_LIST_TYPE_COMPUTE};
  const D3D12_COMMAND_QUEUE_DESC copy_desc = {.Type = D3D12_COMMAND_LIST_TYPE_COPY};
  HRESULT queue_result = device->CreateCommandQueue(&compute_desc, IID_PPV_ARGS(&compute_queue));
  if (SUCCEEDED(queue_result)) {
    queue_result = device->CreateCommandQueue(&copy_desc, IID_PPV_ARGS(&copy_queue));
  }
  if (SUCCEEDED(queue_result)) {
    queue_result = device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE, IID_PPV_ARGS(&compute_allocator));
  }
  if (SUCCEEDED(queue_result)) {
    queue_result = device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY, IID_PPV_ARGS(&copy_allocator));
  }
  if (SUCCEEDED(queue_result)) {
    queue_result = device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY, IID_PPV_ARGS(&download_allocator));
  }
  if (SUCCEEDED(queue_result)) {
    queue_result = device->CreateCommandList(0u, D3D12_COMMAND_LIST_TYPE_COMPUTE, compute_allocator.Get(), nullptr, IID_PPV_ARGS(&compute_list));
  }
  if (SUCCEEDED(queue_result)) {
    queue_result = device->CreateCommandList(0u, D3D12_COMMAND_LIST_TYPE_COPY, copy_allocator.Get(), nullptr, IID_PPV_ARGS(&copy_list));
  }
  if (SUCCEEDED(queue_result)) {
    queue_result = device->CreateFence(0u, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence));
  }
  if (SUCCEEDED(queue_result)) {
    queue_result = compute_list->Close();
  }
  if (SUCCEEDED(queue_result)) {
    queue_result = copy_list->Close();
  }
  if (FAILED(queue_result)) return fail("cannot create the queues", queue_result);
  std::uint64_t fence_value = 0u;


  // Closes and submits a list. Returns the fence value it signals, or 0 when the submission failed.
  auto submit = [&](ID3D12CommandQueue* queue, ID3D12GraphicsCommandList* list, std::uint64_t wait_value) -> std::uint64_t {
    if (FAILED(list->Close())) return 0u;
    if (wait_value != 0u && FAILED(queue->Wait(fence.Get(), wait_value))) return 0u;
    ID3D12CommandList* const lists[] = {list};
    queue->ExecuteCommandLists(1u, lists);
    if (FAILED(queue->Signal(fence.Get(), ++fence_value))) return 0u;
    return fence_value;
  };
  // Waits on the CPU until the fence reaches `value`.
  auto wait_for_gpu = [&](std::uint64_t value) {
    if (fence->GetCompletedValue() < value
        && (FAILED(fence->SetEventOnCompletion(value, fence_event.get())) || WaitForSingleObject(fence_event.get(), nv::GPU_WAIT_MILLISECONDS) != WAIT_OBJECT_0)) {
      return false;
    }
    // A removed device reports every fence value as reached.
    return fence->GetCompletedValue() != UINT64_MAX;
  };
  auto device_failure = [&](const std::string& reason) { return fail(std::format("{} (device removed reason 0x{:08X})", reason, static_cast<std::uint32_t>(device->GetDeviceRemovedReason())), 0); };
  // Tracks what was read and written since the last UAV barrier, as GPU virtual address ranges [begin, end). Also
  // tracks whether a launch is among the recorded steps, since a launch may access any byte.
  std::vector<std::pair<std::uint64_t, std::uint64_t>> unbarriered_reads;
  std::vector<std::pair<std::uint64_t, std::uint64_t>> unbarriered_writes;
  bool unbarriered_launch = false;
  auto uav_barrier = [&]() {
    const D3D12_RESOURCE_BARRIER barrier = {.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV, .UAV = {.pResource = nullptr}};
    compute_list->ResourceBarrier(1u, &barrier);
    unbarriered_reads.clear();
    unbarriered_writes.clear();
    unbarriered_launch = false;
  };
  // Adds a barrier if a recorded step may still be running. Used before a launch and before a list's closing
  // transitions.
  auto barrier_unbarriered_steps = [&]() {
    if (unbarriered_launch || !unbarriered_reads.empty() || !unbarriered_writes.empty()) {
      uav_barrier();
    }
  };
  // Runs a transfer that writes [destination, destination + bytes) and, unless `source` is 0, reads [source, source +
  // bytes). Adds a barrier first if a step since the last barrier wrote a byte that it touches or read a byte that it
  // writes.
  auto run_transfer = [&](nv::TransferKernel kernel, const void* parameters, std::uint64_t units, std::uint64_t destination, std::uint64_t source, std::uint64_t bytes) {
    auto overlaps = [&](const std::vector<std::pair<std::uint64_t, std::uint64_t>>& ranges, std::uint64_t begin) {
      return std::ranges::any_of(ranges, [&](const std::pair<std::uint64_t, std::uint64_t>& range) { return begin < range.second && range.first < begin + bytes; });
    };
    if (unbarriered_launch || overlaps(unbarriered_writes, destination) || overlaps(unbarriered_reads, destination) || (source != 0u && overlaps(unbarriered_writes, source))) {
      uav_barrier();
    }
    unbarriered_writes.emplace_back(destination, destination + bytes);
    if (source != 0u) {
      unbarriered_reads.emplace_back(source, source + bytes);
    }
    const std::uint64_t blocks = (units + nv::TRANSFER_BLOCK_THREADS - 1u) / nv::TRANSFER_BLOCK_THREADS;
    const auto grid = static_cast<std::uint32_t>(std::clamp<std::uint64_t>(blocks, 1u, nv::TRANSFER_MAX_BLOCKS));
    return launch_cubin(compute_list.Get(), transfer_shaders[static_cast<std::size_t>(kernel)], grid, 1u, 1u, parameters, sizeof(nv::CopyParameters));
  };
  auto copy_bytes = [&](std::uint64_t destination, std::uint64_t source, std::uint64_t bytes) {
    const bool aligned = ((destination | source | bytes) % 16u) == 0u;
    const nv::CopyParameters parameters = {.destination = destination, .source = source, .count = (aligned ? bytes / 16u : bytes)};
    return run_transfer((aligned ? nv::TransferKernel::COPY_16 : nv::TransferKernel::COPY_1), &parameters, parameters.count, destination, source, bytes);
  };
  auto fill_bytes = [&](std::uint64_t destination, std::uint8_t value, std::uint64_t bytes) {
    const bool aligned = ((destination | bytes) % 4u) == 0u;
    const nv::FillParameters parameters = {.destination = destination, .value = (aligned ? value * 0x01010101u : value), .count = (aligned ? bytes / 4u : bytes)};
    return run_transfer((aligned ? nv::TransferKernel::FILL_4 : nv::TransferKernel::FILL_1), &parameters, parameters.count, destination, 0u, bytes);
  };
  auto transition = [&](const std::array<ID3D12Resource*, 4>& buffers, D3D12_RESOURCE_STATES before, D3D12_RESOURCE_STATES after) {
    std::array<D3D12_RESOURCE_BARRIER, 4> barriers = {};
    UINT count = 0u;
    for (ID3D12Resource* buffer : buffers) {
      if (buffer == nullptr) continue;
      barriers[count++] = {.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                           .Transition = {.pResource = buffer, .Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, .StateBefore = before, .StateAfter = after}};
    }
    compute_list->ResourceBarrier(count, barriers.data());
  };

  // Clear the table, so unbound slots read zeros.
  if (FAILED(compute_allocator->Reset()) || FAILED(compute_list->Reset(compute_allocator.Get(), nullptr))) return device_failure("cannot record the texture table clear");
  transition({texture_table.Get(), nullptr, nullptr, nullptr}, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
  if (const nv::NvStatus status = fill_bytes(texture_table_address, 0u, texture_table_bytes); status != 0) return fail(std::format("texture table clear: {}", nv_text(status)), status);
  barrier_unbarriered_steps();
  transition({texture_table.Get(), nullptr, nullptr, nullptr}, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
  if (const std::uint64_t cleared = submit(compute_queue.Get(), compute_list.Get(), 0u); cleared == 0u || !wait_for_gpu(cleared)) return device_failure("the texture table clear did not finish");

  // Rounds a launch's dynamic shared bytes up to a few sizes, so launches that differ only in them share one shader. A
  // kernel only indexes the bytes it requested.
  // 46 KiB leaves room for the kernel's static shared memory under the 48 KiB per-block limit. A larger request keeps
  // its exact size.
  auto shared_bytes_bucket = [](std::uint32_t requested) {
    for (const std::uint32_t bucket : {0u, 16384u, 32768u, 47104u}) {
      if (requested <= bucket) return bucket;
    }
    return requested;
  };
  // Kernel shaders by (kernel, block x, y, z, dynamic shared bytes bucket, LaunchVariant), created at their first
  // launch.
  std::map<std::array<std::uint32_t, 6>, nv::NvShader> kernel_shaders;
  auto create_kernel_shader = [&](const std::array<std::uint32_t, 6>& key, nv::NvShader* created) {
    const Symbol& kernel = kernels[key[0]];
    const std::string& ptx = lifted[key[5]][kernel.module];
    const std::uint64_t start = GetTickCount64();
    const nv::NvStatus status = create_cubin(device.Get(), ptx.data(), static_cast<std::uint32_t>(ptx.size()), key[1], key[2], key[3], key[4], kernel.name.c_str(), created);
    if (status == 0) {
      log(std::format("created {} block {}x{}x{} shared {} in {} ms", kernel.name, key[1], key[2], key[3], key[4], GetTickCount64() - start));
    }
    return status;
  };
  // Cache of the launch configurations seen during play, one line each: "<module PTX hash> <LaunchVariant> <block x>
  // <y> <z> <dynamic shared bytes bucket> <kernel>".
  // Each one is created before the host reports ready, so that its first launch does not stall a frame. The game runs
  // PhysX on CUDA until then.
  // A line whose kernel is not registered in a module with that hash is skipped. One that the driver cannot create is
  // left for its first launch.
  const std::filesystem::path cache_path = host_folder / L"renodx-batmanac-physx-host64.cache";
  const std::uint64_t prewarm_start = GetTickCount64();
  std::uint32_t cache_skipped = 0u;
  {
    std::ifstream cache(cache_path);
    for (std::string line; std::getline(cache, line);) {
      std::istringstream fields(line);
      std::uint64_t module_hash = 0u;
      std::uint32_t variant = 0u;
      std::array<std::uint32_t, 3> block = {};
      std::uint32_t shared_bytes = 0u;
      std::string name;
      fields >> std::hex >> module_hash >> std::dec >> variant >> block[0] >> block[1] >> block[2] >> shared_bytes >> name;
      // Skip a line that was cut short (the host ended while writing it) or that contains more than one record.
      if (std::string extra; fields.fail() || (fields >> extra) || block[0] == 0u || block[1] == 0u || block[2] == 0u) {
        ++cache_skipped;
        continue;
      }
      const auto kernel = std::ranges::find_if(kernels, [&](const Symbol& candidate) { return candidate.name == name && module_hashes[candidate.module] == module_hash; });
      if (variant > static_cast<std::uint32_t>(LaunchVariant::COHERENT_TEXTURE_LOADS) || kernel == kernels.end()) {
        ++cache_skipped;
        continue;
      }
      const std::array<std::uint32_t, 6> key = {static_cast<std::uint32_t>(kernel - kernels.begin()), block[0], block[1], block[2], shared_bytes_bucket(shared_bytes), variant};
      if (kernel_shaders.contains(key)) continue;
      if (lifted[variant].empty()) {
        if (const std::string error = lift_modules(LaunchVariant::COHERENT_TEXTURE_LOADS); !error.empty()) return fail(error, 0);
      }
      nv::NvShader created = nullptr;
      if (const nv::NvStatus status = create_kernel_shader(key, &created); status != 0) {
        log(std::format("warning: cached {} (block {}x{}x{}, shared {}) not created: {}", name, block[0], block[1], block[2], shared_bytes, nv_text(status)));
        ++cache_skipped;
        continue;
      }
      kernel_shaders.emplace(key, created);
    }
  }
  log(std::format("{} cached shaders created before ready in {} ms; {} cache lines skipped", kernel_shaders.size(), GetTickCount64() - prewarm_start, cache_skipped));
  // If a previous host left an unfinished line, end it before writing the next one.
  bool cache_ends_mid_line = false;
  if (std::ifstream cache(cache_path, std::ios::binary | std::ios::ate); cache && cache.tellg() > 0) {
    cache.seekg(-1, std::ios::end);
    cache_ends_mid_line = (cache.get() != '\n');
  }
  std::ofstream cache_file(cache_path, std::ios::app);
  if (cache_file && cache_ends_mid_line) {
    cache_file << '\n';
  }
  if (!cache_file) {
    log(std::format("warning: cannot open {} for writing; shaders created in play are not cached", cache_path.string()));
  }

  host_state.store(HostState::READY, std::memory_order_release);
  log("ready");

  // Mirror of PhysX's device range [span_begin, span_end), created by the first SET_SPAN.
  ComPtr<ID3D12Resource> mirror;
  std::uint32_t span_begin = 0u;
  std::uint32_t span_end = 0u;
  D3D12_GPU_VIRTUAL_ADDRESS mirror_address = 0u;
  // The slots set by the TEXTURE_SLOT commands, and the slots currently in the GPU's table (zeros after its clear).
  std::vector<TextureSlot> texture_slots(texture_slot_count);
  std::vector<TextureSlot> texture_table_slots(texture_slot_count);
  const D3D12_GPU_VIRTUAL_ADDRESS texture_table_uploads_address = texture_table_uploads->GetGPUVirtualAddress();
  std::vector<std::byte> parameter_block(MAX_PARAMETER_BYTES + 16u);
  std::uint64_t batches = 0u;
  std::uint64_t launches = 0u;
  std::uint64_t last_report = GetTickCount64();
  int exit_code = 0;

  for (bool running = true; running;) {
    const std::array<HANDLE, 2> waits = {game_process.get(), kick_event.get()};
    const DWORD woken = WaitForMultipleObjects(static_cast<DWORD>(waits.size()), waits.data(), FALSE, INFINITE);
    if (woken == WAIT_FAILED) {
      exit_code = fail(std::format("waiting for the game's batches failed (error {})", GetLastError()), 0);
      break;
    }
    if (woken != WAIT_OBJECT_0 + 1u) break;
    while (running && completed_batches.load(std::memory_order_relaxed) != kicked_batches.load(std::memory_order_acquire)) {
      const std::uint32_t number = completed_batches.load(std::memory_order_relaxed) + 1u;
      const Batch batch = header->batches[number % BATCH_RING_SIZE];
      const Command* batch_commands = commands + batch.first_command;
      std::uint32_t first = 0u;
      // For a new span, create a new mirror and copy over the bytes that overlap the old one. The add-on puts SET_SPAN
      // at the start of a batch, after every earlier batch has completed.
      if (batch.command_count != 0u && batch_commands[0].type == CommandType::SET_SPAN) {
        const std::uint32_t new_begin = batch_commands[0].device_address;
        const std::uint32_t new_end = batch_commands[0].other_device_address;
        ComPtr<ID3D12Resource> new_mirror;
        if (const HRESULT result = create_buffer(D3D12_HEAP_TYPE_DEFAULT, new_end - new_begin, &new_mirror); FAILED(result)) {
          exit_code = fail(std::format("cannot create the {} MiB device mirror", (new_end - new_begin) >> 20u), result);
          break;
        }
        const std::uint32_t overlap_begin = (std::max)(new_begin, span_begin);
        const std::uint32_t overlap_end = (std::min)(new_end, span_end);
        if (mirror != nullptr && overlap_begin < overlap_end) {
          if (FAILED(copy_allocator->Reset()) || FAILED(copy_list->Reset(copy_allocator.Get(), nullptr))) {
            exit_code = device_failure("cannot record the mirror move");
            break;
          }
          copy_list->CopyBufferRegion(new_mirror.Get(), overlap_begin - new_begin, mirror.Get(), overlap_begin - span_begin, overlap_end - overlap_begin);
          if (const std::uint64_t moved = submit(copy_queue.Get(), copy_list.Get(), 0u); moved == 0u || !wait_for_gpu(moved)) {
            exit_code = device_failure("the mirror move did not finish");
            break;
          }
        }
        mirror = std::move(new_mirror);
        mirror_address = mirror->GetGPUVirtualAddress();
        span_begin = new_begin;
        span_end = new_end;
        first = 1u;
        log(std::format("mirror 0x{:08X}-0x{:08X} ({} MiB) at GPU 0x{:X}", span_begin, span_end, (span_end - span_begin) >> 20u, mirror_address));
      }
      if (mirror == nullptr && batch.command_count > first) {
        exit_code = fail("a batch came before the device span", 0);
        break;
      }


      std::uint64_t uploaded = 0u;
      if (batch.upload_end > batch.upload_begin) {
        std::memcpy(upload_mapped + batch.upload_begin, upload_arena + batch.upload_begin, batch.upload_end - batch.upload_begin);
        if (FAILED(copy_allocator->Reset()) || FAILED(copy_list->Reset(copy_allocator.Get(), nullptr))) {
          exit_code = device_failure("cannot record the upload");
          break;
        }
        copy_list->CopyBufferRegion(upload_staging.Get(), batch.upload_begin, upload_heap.Get(), batch.upload_begin, batch.upload_end - batch.upload_begin);
        uploaded = submit(copy_queue.Get(), copy_list.Get(), 0u);
        if (uploaded == 0u) {
          exit_code = device_failure("cannot submit the upload");
          break;
        }
      }

      if (FAILED(compute_allocator->Reset()) || FAILED(compute_list->Reset(compute_allocator.Get(), nullptr))) {
        exit_code = device_failure("cannot record the batch");
        break;
      }
      const std::array<ID3D12Resource*, 4> list_buffers = {mirror.Get(), upload_staging.Get(), download_staging.Get(), texture_table.Get()};
      transition(list_buffers, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
      const D3D12_GPU_VIRTUAL_ADDRESS upload_address = upload_staging->GetGPUVirtualAddress();
      const D3D12_GPU_VIRTUAL_ADDRESS download_address = download_staging->GetGPUVirtualAddress();
      // Returns the mirror's GPU address of [device_address, device_address + bytes), or 0 when the range is outside
      // the span.
      auto mirrored = [&](std::uint32_t device_address, std::uint64_t bytes) -> D3D12_GPU_VIRTUAL_ADDRESS {
        if (device_address < span_begin || device_address + bytes > span_end) return 0u;
        return mirror_address + (device_address - span_begin);
      };
      std::string failure;
      nv::NvStatus status = 0;
      std::uint32_t texture_table_writes = 0u;
      for (std::uint32_t index = first; index < batch.command_count && failure.empty() && status == 0; ++index) {
        const Command& command = batch_commands[index];
        const bool transfer = command.type == CommandType::UPLOAD || command.type == CommandType::COPY || command.type == CommandType::DOWNLOAD || command.type == CommandType::FILL;
        if (transfer && command.bytes == 0u) continue;
        switch (command.type) {
          case CommandType::UPLOAD:
            if (const D3D12_GPU_VIRTUAL_ADDRESS destination = mirrored(command.device_address, command.bytes); destination != 0u) {
              status = copy_bytes(destination, upload_address + command.arena_offset, command.bytes);
            } else {
              failure = std::format("upload of {} bytes to 0x{:08X} outside the span", command.bytes, command.device_address);
            }
            break;
          case CommandType::COPY: {
            const D3D12_GPU_VIRTUAL_ADDRESS destination = mirrored(command.device_address, command.bytes);
            const D3D12_GPU_VIRTUAL_ADDRESS source = mirrored(command.other_device_address, command.bytes);
            if (destination != 0u && source != 0u) {
              status = copy_bytes(destination, source, command.bytes);
            } else {
              failure = std::format("copy of {} bytes 0x{:08X} -> 0x{:08X} outside the span", command.bytes, command.other_device_address, command.device_address);
            }
            break;
          }
          case CommandType::DOWNLOAD:
            if (const D3D12_GPU_VIRTUAL_ADDRESS source = mirrored(command.other_device_address, command.bytes); source != 0u) {
              status = copy_bytes(download_address + command.arena_offset, source, command.bytes);
            } else {
              failure = std::format("download of {} bytes from 0x{:08X} outside the span", command.bytes, command.other_device_address);
            }
            break;
          case CommandType::FILL:
            if (const D3D12_GPU_VIRTUAL_ADDRESS destination = mirrored(command.device_address, command.bytes); destination != 0u) {
              status = fill_bytes(destination, static_cast<std::uint8_t>(command.value & 0xFFu), command.bytes);
            } else {
              failure = std::format("fill of {} bytes at 0x{:08X} outside the span", command.bytes, command.device_address);
            }
            break;
          case CommandType::TEXTURE_SLOT:
            std::memcpy(&texture_slots[command.registration], upload_arena + command.arena_offset, sizeof(TextureSlot));
            break;
          case CommandType::LAUNCH: {
            const std::array<std::uint32_t, 6> key = {command.registration, command.block[0], command.block[1], command.block[2], shared_bytes_bucket(command.shared_bytes), command.value};
            auto shader = kernel_shaders.find(key);
            if (shader == kernel_shaders.end()) {
              if (command.value > static_cast<std::uint32_t>(LaunchVariant::COHERENT_TEXTURE_LOADS)) {
                failure = std::format("launch variant {} is not known", command.value);
                break;
              }
              if (lifted[command.value].empty()) {
                failure = lift_modules(LaunchVariant::COHERENT_TEXTURE_LOADS);
                if (!failure.empty()) break;
              }
              nv::NvShader created = nullptr;
              status = create_kernel_shader(key, &created);
              if (status != 0) {
                failure = std::format("cannot create {} (block {}x{}x{}, shared {}): {}", kernels[key[0]].name, key[1], key[2], key[3], key[4], nv_text(status));
                break;
              }
              shader = kernel_shaders.emplace(key, created).first;
              if (cache_file) {
                cache_file << std::format("{:016X} {} {} {} {} {} {}\n", module_hashes[kernels[key[0]].module], key[5], key[1], key[2], key[3], key[4], kernels[key[0]].name);
                cache_file.flush();
              }
            }
            if (reads_textures[command.registration] && std::memcmp(texture_slots.data(), texture_table_slots.data(), texture_table_bytes) != 0) {
              assert(texture_table_writes < TEXTURE_TABLE_WRITES);
              const std::uint64_t offset = texture_table_writes++ * texture_table_bytes;
              std::memcpy(texture_table_uploads_mapped + offset, texture_slots.data(), texture_table_bytes);
              status = copy_bytes(texture_table_address, texture_table_uploads_address + offset, texture_table_bytes);
              if (status != 0) break;
              texture_table_slots = texture_slots;
            }
            barrier_unbarriered_steps();
            // CUDA's parameters, then base_delta at the next 8-byte boundary, matching the lifted entry's declaration.
            const std::uint32_t delta_offset = (command.bytes + 7u) & ~7u;
            const std::uint64_t base_delta = mirror_address - span_begin;
            std::memcpy(parameter_block.data(), upload_arena + command.arena_offset, command.bytes);
            std::memset(parameter_block.data() + command.bytes, 0, delta_offset - command.bytes);
            std::memcpy(parameter_block.data() + delta_offset, &base_delta, sizeof(base_delta));
            status = launch_cubin(compute_list.Get(), shader->second, command.grid[0], command.grid[1], command.grid[2], parameter_block.data(), delta_offset + static_cast<std::uint32_t>(sizeof(base_delta)));
            unbarriered_launch = true;
            ++launches;
            break;
          }
          case CommandType::SET_SPAN:
            failure = "a device span change inside a batch";
            break;
        }
      }
      if (!failure.empty() || status != 0) {
        exit_code = fail((failure.empty() ? std::format("batch {}: a launch failed: {}", number, nv_text(status)) : std::format("batch {}: {}", number, failure)), status);
        break;
      }
      barrier_unbarriered_steps();
      transition(list_buffers, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
      std::uint64_t finished = submit(compute_queue.Get(), compute_list.Get(), uploaded);
      if (finished == 0u) {
        exit_code = device_failure("cannot submit the batch");
        break;
      }
      if (batch.download_end > batch.download_begin) {
        if (FAILED(download_allocator->Reset()) || FAILED(copy_list->Reset(download_allocator.Get(), nullptr))) {
          exit_code = device_failure("cannot record the readback");
          break;
        }
        copy_list->CopyBufferRegion(readback_heap.Get(), batch.download_begin, download_staging.Get(), batch.download_begin, batch.download_end - batch.download_begin);
        finished = submit(copy_queue.Get(), copy_list.Get(), finished);
        if (finished == 0u) {
          exit_code = device_failure("cannot submit the readback");
          break;
        }
      }
      const bool batch_finished = wait_for_gpu(finished);
      const HRESULT removed_reason = device->GetDeviceRemovedReason();
      const std::uint64_t completed_value = fence->GetCompletedValue();
      std::string stopped;
      if (!batch_finished) {
        stopped = std::format("did not finish within {} ms", nv::GPU_WAIT_MILLISECONDS);
      } else if (removed_reason != S_OK || completed_value == UINT64_MAX) {
        stopped = "ended on a removed device";
      }
      if (!stopped.empty()) {
        log(std::format("batch {} {}: device removed reason 0x{:08X}, fence {} of {}, {} commands", number, stopped, static_cast<std::uint32_t>(removed_reason), completed_value, finished,
                        batch.command_count));
        for (std::uint32_t index = 0u; index < batch.command_count; ++index) {
          const Command& command = batch_commands[index];
          std::string line;
          switch (command.type) {
            case CommandType::SET_SPAN:
              line = std::format("SET_SPAN 0x{:08X}-0x{:08X}", command.device_address, command.other_device_address);
              break;
            case CommandType::UPLOAD:
              line = std::format("UPLOAD {} bytes, arena 0x{:X} -> 0x{:08X}", command.bytes, command.arena_offset, command.device_address);
              break;
            case CommandType::COPY:
              line = std::format("COPY {} bytes, 0x{:08X} -> 0x{:08X}", command.bytes, command.other_device_address, command.device_address);
              break;
            case CommandType::DOWNLOAD:
              line = std::format("DOWNLOAD {} bytes, 0x{:08X} -> arena 0x{:X}", command.bytes, command.other_device_address, command.arena_offset);
              break;
            case CommandType::FILL:
              line = std::format("FILL {} bytes at 0x{:08X} with 0x{:02X}", command.bytes, command.device_address, command.value & 0xFFu);
              break;
            case CommandType::TEXTURE_SLOT: {
              TextureSlot slot = {};
              std::memcpy(&slot, upload_arena + command.arena_offset, sizeof(slot));
              line = std::format("TEXTURE_SLOT {}: 0x{:08X}, {} elements of {} channels", textures[command.registration].name, slot.device_address, slot.count, slot.channels);
              break;
            }
            case CommandType::LAUNCH: {
              line = std::format("LAUNCH {} grid {}x{}x{} block {}x{}x{} shared {} variant {}, {} parameter bytes:", kernels[command.registration].name, command.grid[0],
                                 command.grid[1], command.grid[2], command.block[0], command.block[1], command.block[2], command.shared_bytes, command.value, command.bytes);
              for (std::uint32_t word = 0u; word * 4u < command.bytes; ++word) {
                std::uint32_t value = 0u;
                std::memcpy(&value, upload_arena + command.arena_offset + word * 4u, (std::min)(4u, command.bytes - word * 4u));
                line += std::format(" {:08X}", value);
              }
              break;
            }
          }
          const bool transfer = command.type == CommandType::UPLOAD || command.type == CommandType::COPY || command.type == CommandType::DOWNLOAD || command.type == CommandType::FILL;
          if (transfer && command.bytes == 0u) {
            line += " (skipped: 0 bytes)";
          }
          log(std::format("  [{}] {}", index, line));
        }
        exit_code = fail(std::format("batch {} {} (device removed reason 0x{:08X})", number, stopped, static_cast<std::uint32_t>(removed_reason)), removed_reason);
        break;
      }
      if (batch.download_end > batch.download_begin) {
        std::memcpy(download_arena + batch.download_begin, readback_mapped + batch.download_begin, batch.download_end - batch.download_begin);
      }
      completed_batches.store(number, std::memory_order_release);
      SetEvent(done_event.get());
      ++batches;
      if (const std::uint64_t now = GetTickCount64(); now - last_report >= 10000u) {
        log(std::format("{} batches, {} launches, {} kernel shaders", batches, launches, kernel_shaders.size()));
        last_report = now;
      }
    }
    running = (exit_code == 0);
  }

  // Every batch has been waited for, so no GPU work uses the shaders anymore.
  for (const auto& [key, shader] : kernel_shaders) {
    destroy_cubin(device.Get(), shader);
  }
  for (nv::NvShader shader : transfer_shaders) {
    destroy_cubin(device.Get(), shader);
  }
  log(exit_code == 0 ? "PhysX bridge host stopped" : "PhysX bridge host failed");
  return exit_code;
}

}  // namespace batmanac::physx_bridge
