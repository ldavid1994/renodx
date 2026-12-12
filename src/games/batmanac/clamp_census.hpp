/*
 * Copyright (C) 2026 RenoDX contributors
 * Copyright (C) 2026 boostedwarr
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <d3d11.h>
#include <Windows.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <initializer_list>
#include <iterator>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include <include/reshade.hpp>

#include "../../mods/shader.hpp"
#include "../../utils/path.hpp"

// Debug clamp census: probes from renodx-dev/clamp_census (0x<hash>_<first slot>_<slot count>.cso) replace their shaders and
// record each clamp's largest input and pixels over 1 in a raw buffer at u7, read back READBACK_LATENCY_FRAMES later.
namespace batmanac::clamp_census {

constexpr UINT CENSUS_UAV_SLOT = 7u;
constexpr uint32_t SLOT_UINTS = 2u;
// Bounds the slots a probe name can claim, so a malformed name cannot size the buffers.
constexpr uint32_t MAX_SLOTS = 1u << 16u;
// Probes are a few KB; a larger file is rejected before its bytes are allocated.
constexpr uint32_t MAX_PROBE_BYTES = 1u << 20u;
constexpr size_t READBACK_LATENCY_FRAMES = 2u;
constexpr float SCREENSHOT_THRESHOLD = 1.05f;
// A slot's log line repeats only when its max grows by this factor.
constexpr float LOG_GROWTH = 1.1f;

struct ProbedShader {
  uint32_t hash = 0u;
  uint32_t first_slot = 0u;
  uint32_t slot_count = 0u;
  bool drew = false;
  bool screenshot_saved = false;
};

struct SlotTotal {
  float max_value = 0.f;
  uint64_t pixels_over_one = 0u;
  float logged_max = 0.f;
};

// The game draws and presents on one render thread with one D3D11 device, so this state has no lock.
static std::vector<std::vector<uint8_t>> probe_code;
static std::vector<ProbedShader> probed_shaders;
static std::vector<SlotTotal> slot_totals;
static reshade::api::device* census_device = nullptr;
static ID3D11Buffer* census_buffer = nullptr;
static ID3D11UnorderedAccessView* census_view = nullptr;
static std::array<ID3D11Buffer*, READBACK_LATENCY_FRAMES + 1u> readback_buffers = {};
static uint64_t census_frame = 0u;

static void ReleaseCensusResources() {
  for (IUnknown* object : std::initializer_list<IUnknown*>{census_view, census_buffer}) {
    if (object != nullptr) {
      object->Release();
    }
  }
  for (ID3D11Buffer*& buffer : readback_buffers) {
    if (buffer != nullptr) {
      buffer->Release();
      buffer = nullptr;
    }
  }
  census_view = nullptr;
  census_buffer = nullptr;
  census_device = nullptr;
  census_frame = 0u;
}

static void OnInitDevice(reshade::api::device* device) {
  if (device->get_api() != reshade::api::device_api::d3d11) return;
  if (census_device != nullptr) {
    reshade::log::message(reshade::log::level::info, "clamp census: a second D3D11 device is not probed");
    return;
  }
  auto* native_device = reinterpret_cast<ID3D11Device*>(device->get_native());
  const UINT byte_width = static_cast<UINT>(slot_totals.size()) * SLOT_UINTS * sizeof(uint32_t);
  const D3D11_BUFFER_DESC census_desc = {
      .ByteWidth = byte_width,
      .Usage = D3D11_USAGE_DEFAULT,
      .BindFlags = D3D11_BIND_UNORDERED_ACCESS,
      .MiscFlags = D3D11_RESOURCE_MISC_BUFFER_ALLOW_RAW_VIEWS,
  };
  std::vector<uint32_t> initial(byte_width / sizeof(uint32_t), 0u);
  const D3D11_SUBRESOURCE_DATA initial_data = {.pSysMem = initial.data()};
  const char* step = "buffer";
  HRESULT result = native_device->CreateBuffer(&census_desc, &initial_data, &census_buffer);
  if (SUCCEEDED(result)) {
    step = "unordered access view";
    const D3D11_UNORDERED_ACCESS_VIEW_DESC view_desc = {
        .Format = DXGI_FORMAT_R32_TYPELESS,
        .ViewDimension = D3D11_UAV_DIMENSION_BUFFER,
        .Buffer = {.FirstElement = 0u, .NumElements = byte_width / sizeof(uint32_t), .Flags = D3D11_BUFFER_UAV_FLAG_RAW},
    };
    result = native_device->CreateUnorderedAccessView(census_buffer, &view_desc, &census_view);
  }
  const D3D11_BUFFER_DESC readback_desc = {
      .ByteWidth = byte_width,
      .Usage = D3D11_USAGE_STAGING,
      .CPUAccessFlags = D3D11_CPU_ACCESS_READ,
  };
  for (ID3D11Buffer*& buffer : readback_buffers) {
    if (FAILED(result)) break;
    step = "readback buffer";
    result = native_device->CreateBuffer(&readback_desc, nullptr, &buffer);
  }
  if (FAILED(result)) {
    reshade::log::message(reshade::log::level::error,
                          std::format("clamp census: cannot create its {} (0x{:08X}); census off", step, static_cast<uint32_t>(result)).c_str());
    assert(false);
    ReleaseCensusResources();
    return;
  }
  census_device = device;
  // Skipped probes leave gaps in the slot numbers, so the slots are counted per probe.
  uint32_t probed_slots = 0u;
  for (const ProbedShader& shader : probed_shaders) {
    probed_slots += shader.slot_count;
  }
  reshade::log::message(reshade::log::level::info,
                        std::format("clamp census: {} probed shaders, {} clamp slots", probed_shaders.size(), probed_slots).c_str());
}

static void OnDestroyDevice(reshade::api::device* device) {
  if (device != census_device) return;
  ReleaseCensusResources();
}

static void OnReShadePresent(reshade::api::effect_runtime* runtime) {
  if (runtime->get_device() != census_device || census_view == nullptr) return;
  auto* context = reinterpret_cast<ID3D11DeviceContext*>(runtime->get_command_queue()->get_immediate_command_list()->get_native());

  if (census_frame >= READBACK_LATENCY_FRAMES) {
    ID3D11Buffer* readback_buffer = readback_buffers[(census_frame - READBACK_LATENCY_FRAMES) % readback_buffers.size()];
    D3D11_MAPPED_SUBRESOURCE mapped = {};
    const HRESULT result = context->Map(readback_buffer, 0u, D3D11_MAP_READ, 0u, &mapped);
    if (FAILED(result)) {
      reshade::log::message(reshade::log::level::error,
                            std::format("clamp census: cannot read its buffer (0x{:08X}); census off", static_cast<uint32_t>(result)).c_str());
      assert(false);
      ReleaseCensusResources();
      return;
    }
    const std::span<const uint32_t> frame_values(static_cast<const uint32_t*>(mapped.pData), slot_totals.size() * SLOT_UINTS);
    for (ProbedShader& shader : probed_shaders) {
      for (uint32_t slot = shader.first_slot; slot < shader.first_slot + shader.slot_count; ++slot) {
        const float frame_max = std::bit_cast<float>(frame_values[slot * SLOT_UINTS]);
        SlotTotal& total = slot_totals[slot];
        total.max_value = std::max(total.max_value, frame_max);
        total.pixels_over_one += frame_values[(slot * SLOT_UINTS) + 1u];
        const bool first_over_one = total.max_value > 1.f && total.logged_max <= 1.f;
        // Strictly larger too, so an infinite maximum logs once.
        const bool grew = total.max_value > total.logged_max && total.max_value >= total.logged_max * LOG_GROWTH;
        if (total.max_value > 0.f && (first_over_one || grew)) {
          total.logged_max = total.max_value;
          reshade::log::message(reshade::log::level::info,
                                std::format("clamp census: 0x{:08X} slot {}: max {}, {} pixels over 1",
                                            shader.hash, slot, total.max_value, total.pixels_over_one)
                                    .c_str());
        }
        if (frame_max > SCREENSHOT_THRESHOLD && !shader.screenshot_saved) {
          shader.screenshot_saved = true;
          runtime->save_screenshot(std::format("clamp_0x{:08X}", shader.hash).c_str());
          reshade::log::message(reshade::log::level::info,
                                std::format("clamp census: 0x{:08X} clips (slot {}, {}); screenshot requested", shader.hash, slot, frame_max).c_str());
        }
      }
    }
    context->Unmap(readback_buffer, 0u);
  }

  context->CopyResource(readback_buffers[census_frame % readback_buffers.size()], census_buffer);
  const std::array<UINT, 4> zeros = {};
  context->ClearUnorderedAccessViewUint(census_view, zeros.data());
  ++census_frame;
}

// Probes replace their shaders through custom_shaders, so they load before mods::shader attaches.
static void Use(DWORD fdw_reason, renodx::mods::shader::CustomShaders* custom_shaders) {
  switch (fdw_reason) {
    case DLL_PROCESS_ATTACH: {
      const std::filesystem::path executable_folder = renodx::utils::path::GetExecutableBasePath();
      if (executable_folder.empty()) {
        reshade::log::message(reshade::log::level::error, std::format("clamp census: cannot get the game's folder ({}); census off", GetLastError()).c_str());
        return;
      }
      const std::filesystem::path probe_folder = executable_folder / renodx::utils::path::default_output_folder / L"clamp_census";
      // UTF-8, as the narrow code page conversion of path::string() throws on characters outside it.
      const std::u8string probe_folder_utf8 = probe_folder.u8string();
      const std::string_view probe_folder_text(reinterpret_cast<const char*>(probe_folder_utf8.data()), probe_folder_utf8.size());
      std::error_code folder_error;
      const std::filesystem::file_status folder_status = std::filesystem::status(probe_folder, folder_error);
      if (folder_status.type() == std::filesystem::file_type::not_found) {
        reshade::log::message(reshade::log::level::info, "clamp census: no renodx-dev/clamp_census folder; census off");
        return;
      }
      if (folder_error) {
        reshade::log::message(reshade::log::level::error,
                              std::format("clamp census: cannot read {}: {}; census off", probe_folder_text, folder_error.message()).c_str());
        return;
      }
      if (folder_status.type() != std::filesystem::file_type::directory) {
        reshade::log::message(reshade::log::level::error, std::format("clamp census: {} is not a folder; census off", probe_folder_text).c_str());
        return;
      }
      // Incremented with an error code: the throwing increment of a range-based loop would escape DllMain.
      std::filesystem::directory_iterator entries(probe_folder, folder_error);
      for (; !folder_error && entries != std::filesystem::directory_iterator(); entries.increment(folder_error)) {
        const std::filesystem::directory_entry& entry = *entries;
        // Narrowing a name outside the code page throws, so other files are skipped before conversion.
        const std::wstring wide_name = entry.path().filename().wstring();
        if (!std::ranges::all_of(wide_name, [](wchar_t c) { return c < 0x80; })) continue;
        std::string file_name;
        std::ranges::transform(wide_name, std::back_inserter(file_name), [](wchar_t c) { return static_cast<char>(c); });
        ProbedShader shader = {};
        const char* const name_end = file_name.data() + file_name.size();
        // Steps over the separator after a number, staying inside the name.
        auto after = [name_end](const char* position) { return position == name_end ? position : position + 1; };
        const auto [hash_end, hash_error] = std::from_chars(file_name.data() + std::min<size_t>(2u, file_name.size()), name_end, shader.hash, 16);
        const auto [first_end, first_error] = std::from_chars(after(hash_end), name_end, shader.first_slot);
        const auto [count_end, count_error] = std::from_chars(after(first_end), name_end, shader.slot_count);
        // Only the exact name the parsed numbers print back to: no copies with extra suffixes or other spellings.
        if (hash_error != std::errc() || first_error != std::errc() || count_error != std::errc()
            || file_name != std::format("0x{:08X}_{}_{}.cso", shader.hash, shader.first_slot, shader.slot_count)) {
          continue;
        }
        // Hash 0 is reserved for shader-independent callbacks.
        if (shader.hash == 0u) {
          reshade::log::message(reshade::log::level::warning, std::format("clamp census: {} has no shader hash; not probed", file_name).c_str());
          continue;
        }
        if (shader.slot_count == 0u || shader.first_slot >= MAX_SLOTS || shader.slot_count > MAX_SLOTS - shader.first_slot) {
          reshade::log::message(reshade::log::level::warning, std::format("clamp census: {} has an invalid slot range; not probed", file_name).c_str());
          continue;
        }
        const bool overlaps = std::ranges::any_of(probed_shaders, [&shader](const ProbedShader& other) {
          return shader.first_slot < other.first_slot + other.slot_count && other.first_slot < shader.first_slot + shader.slot_count;
        });
        if (overlaps) {
          reshade::log::message(reshade::log::level::warning,
                                std::format("clamp census: {} shares slots with another probe; not probed", file_name).c_str());
          continue;
        }
        std::ifstream file(entry.path(), std::ios::binary);
        if (!file) {
          reshade::log::message(reshade::log::level::error, std::format("clamp census: cannot open {} in {}", file_name, probe_folder_text).c_str());
          continue;
        }
        std::error_code size_error;
        const uintmax_t file_size = entry.file_size(size_error);
        if (size_error) {
          reshade::log::message(reshade::log::level::error,
                                std::format("clamp census: cannot get the size of {}: {}", file_name, size_error.message()).c_str());
          continue;
        }
        // A shader container starts with "DXBC" and records its total size at byte 24. It is checked against the file
        // before the rest is read, so a cut-off or padded copy is skipped instead of failing shader creation.
        constexpr uint32_t DXBC_MAGIC = 0x43425844u;
        std::array<uint8_t, 28> header = {};
        file.read(reinterpret_cast<char*>(header.data()), header.size());
        uint32_t container_magic = 0u;
        uint32_t container_size = 0u;
        if (file.gcount() == static_cast<std::streamsize>(header.size())) {
          std::memcpy(&container_magic, header.data(), sizeof(container_magic));
          std::memcpy(&container_size, header.data() + 24, sizeof(container_size));
        }
        if (container_magic != DXBC_MAGIC || container_size != file_size || container_size > MAX_PROBE_BYTES) {
          reshade::log::message(reshade::log::level::warning, std::format("clamp census: {} is not a complete shader; not probed", file_name).c_str());
          continue;
        }
        std::vector<uint8_t> code(container_size);
        std::ranges::copy(header, code.begin());
        file.read(reinterpret_cast<char*>(code.data() + header.size()), static_cast<std::streamsize>(container_size - header.size()));
        if (!file) {
          reshade::log::message(reshade::log::level::error, std::format("clamp census: cannot read {} in {}", file_name, probe_folder_text).c_str());
          continue;
        }
        // Moving the outer vector keeps each inner buffer, so the spans below stay valid.
        probe_code.push_back(std::move(code));
        const size_t index = probed_shaders.size();
        const auto [probe_entry, inserted] = custom_shaders->emplace(
            shader.hash,
            renodx::mods::shader::CustomShader{
                .crc32 = shader.hash,
                .code = probe_code.back(),
                .on_draw = [index](reshade::api::command_list* cmd_list) {
                  ProbedShader& probed = probed_shaders[index];
                  if (!probed.drew) {
                    probed.drew = true;
                    reshade::log::message(reshade::log::level::info, std::format("clamp census: 0x{:08X} drew", probed.hash).c_str());
                  }
                  if (cmd_list->get_device() != census_device || census_view == nullptr) return true;
                  // Keeps the game's render targets; its next OMSetRenderTargets unbinds the view again.
                  auto* context = reinterpret_cast<ID3D11DeviceContext*>(cmd_list->get_native());
                  context->OMSetRenderTargetsAndUnorderedAccessViews(D3D11_KEEP_RENDER_TARGETS_AND_DEPTH_STENCIL, nullptr, nullptr,
                                                                     CENSUS_UAV_SLOT, 1u, &census_view, nullptr);
                  return true;
                },
            });
        if (!inserted) {
          reshade::log::message(reshade::log::level::warning,
                                std::format("clamp census: 0x{:08X} already has a custom shader; not probed", shader.hash).c_str());
          probe_code.pop_back();
          continue;
        }
        slot_totals.resize(std::max<size_t>(slot_totals.size(), shader.first_slot + shader.slot_count));
        probed_shaders.push_back(shader);
      }
      if (folder_error) {
        reshade::log::message(reshade::log::level::error,
                              std::format("clamp census: cannot list {}: {}", probe_folder_text, folder_error.message()).c_str());
      }
      if (probed_shaders.empty()) {
        reshade::log::message(reshade::log::level::info, std::format("clamp census: no usable probes in {}; census off", probe_folder_text).c_str());
        return;
      }
      reshade::register_event<reshade::addon_event::init_device>(OnInitDevice);
      reshade::register_event<reshade::addon_event::destroy_device>(OnDestroyDevice);
      reshade::register_event<reshade::addon_event::reshade_present>(OnReShadePresent);
      break;
    }
    case DLL_PROCESS_DETACH:
      if (probed_shaders.empty()) return;
      reshade::unregister_event<reshade::addon_event::reshade_present>(OnReShadePresent);
      reshade::unregister_event<reshade::addon_event::destroy_device>(OnDestroyDevice);
      reshade::unregister_event<reshade::addon_event::init_device>(OnInitDevice);
      break;
  }
}

}  // namespace batmanac::clamp_census
