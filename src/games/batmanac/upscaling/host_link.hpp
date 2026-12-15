/*
 * Copyright (C) 2026 boostedwarr
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <d3d11_4.h>
#include <dxgi1_2.h>
#include <Windows.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <format>
#include <initializer_list>
#include <mutex>
#include <new>
#include <ratio>
#include <string>
#include <string_view>

#include <include/reshade.hpp>

#include "./host_protocol.h"
#include "./upscaling_types.hpp"
#include "./upscaling_state.hpp"

namespace batmanac::upscaling {

// DLSS ships only for x64, so the upscaler (DLSS or FSR) runs in a 64-bit host process. The add-on writes the inputs
// into shared textures, signals the host, and composites the host's output over the scene once the GPU has it. The CPU
// normally finds the host's answer to the previous frame already there.
// Any failure turns anti-aliasing off until the device is recreated, and the scene then stays as the game drew it. A
// failed evaluation may be detected one frame late, so that frame can still show the previous output.
struct HostLink {
  HANDLE mapping = nullptr;
  HANDLE request_event = nullptr;
  HANDLE done_event = nullptr;
  HANDLE host_process = nullptr;
  // When the host was started. It must report ready within HOST_READY_MILLISECONDS.
  std::uint64_t host_started_tick = 0u;
  // Set at device creation: the path of the host next to this add-on, and the game's GPU.
  std::wstring host_path;
  LUID adapter_luid = {};
  SharedBlock* block = nullptr;
  std::array<ID3D11Texture2D*, SHARED_TEXTURE_COUNT> textures = {};
  std::array<HANDLE, SHARED_TEXTURE_COUNT> shared_handles = {};
  ID3D11Fence* fence = nullptr;
  HANDLE fence_handle = nullptr;
  ID3D11DeviceContext4* context = nullptr;
  // The last fence value signaled by the host. Each request waits for this value plus one.
  std::uint64_t done_value = 0u;
  // Whether a request's answer is still unread. It is read at the next request and has normally arrived long before.
  bool pending = false;
  // Whether the last answer was a frame evaluated with the requested preset. The host's feature is then ready, so the
  // next request does not need to wait for its answer.
  bool steady = false;
  float steady_preset = 0.f;
  ID3D11UnorderedAccessView* depth_uav = nullptr;
  ID3D11UnorderedAccessView* motion_vector_uav = nullptr;
  ID3D11UnorderedAccessView* bias_mask_uav = nullptr;
  ID3D11ShaderResourceView* output_srv = nullptr;
  ID3D11UnorderedAccessView* transparency_composition_uav = nullptr;
  ID3D11UnorderedAccessView* color_uav = nullptr;
  // Motion vectors and depth from the input pass, used by the motion blur after the composite's wait.
  ID3D11ShaderResourceView* motion_vector_srv = nullptr;
  ID3D11ShaderResourceView* depth_srv = nullptr;
  std::uint32_t width = 0u;
  std::uint32_t height = 0u;
  // The upscaler that the textures were created for.
  float upscaler = 0.f;
  bool failed = false;
};

static HostLink host_link;

// Also stops the camera jitter, which would shake the image without the upscaler.
static void TurnOffAntiAliasing(std::string_view reason) {
  host_link.failed = true;
  aa_enabled = 0.f;
  aa_resolving.store(false);
  // Format on the stack, since the Debug library's strings allocate even when empty.
  std::array<char, 512> line = {};
  std::snprintf(line.data(), line.size(), "batmanac upscaling: %.*s; anti-aliasing off", static_cast<int>(reason.size()), reason.data());
  reshade::log::message(reshade::log::level::warning, line.data());
  std::array<char, 512> status = {};
  std::snprintf(status.data(), status.size(), "Off: %.*s", static_cast<int>(reason.size()), reason.data());
  try {
    // Assign in one step, so that running out of memory keeps the previous text.
    const std::unique_lock lock(upscaler_status.mutex);
    upscaler_status.text.assign(status.data());
  } catch (const std::bad_alloc&) {
    // No-op: when out of memory, the settings keep the previous status text. The log already has the reason.
  }
}

// Engine detours also run on the game thread, while TurnOffAntiAliasing writes render-thread settings. The detour only
// stores the operation here, and the next present turns anti-aliasing off.
static std::atomic<const char*> out_of_memory_operation = nullptr;

// Runs the add-on's work in an engine detour or ReShade callback. If it runs out of memory, the records may be half
// written, so resolving stops immediately and the next present turns anti-aliasing off for the session. The caller
// still makes the game's call exactly once.
template <typename Work>
static void RunAtBoundary(const char* operation, Work&& work) noexcept {
  try {
    work();
  } catch (const std::bad_alloc&) {
    aa_resolving.store(false);
    const char* none = nullptr;
    out_of_memory_operation.compare_exchange_strong(none, operation);
  }
}

static void ReleaseSharedTextures() {
  for (IUnknown* view : std::initializer_list<IUnknown*>{host_link.color_uav, host_link.depth_uav, host_link.motion_vector_uav, host_link.bias_mask_uav, host_link.output_srv,
                                                          host_link.transparency_composition_uav, host_link.motion_vector_srv, host_link.depth_srv}) {
    if (view != nullptr) {
      view->Release();
    }
  }
  host_link.color_uav = nullptr;
  host_link.depth_uav = nullptr;
  host_link.motion_vector_uav = nullptr;
  host_link.bias_mask_uav = nullptr;
  host_link.output_srv = nullptr;
  host_link.transparency_composition_uav = nullptr;
  host_link.motion_vector_srv = nullptr;
  host_link.depth_srv = nullptr;
  for (std::uint32_t i = 0u; i < SHARED_TEXTURE_COUNT; ++i) {
    if (host_link.textures[i] != nullptr) {
      host_link.textures[i]->Release();
    }
    if (host_link.shared_handles[i] != nullptr) {
      CloseHandle(host_link.shared_handles[i]);
    }
    host_link.textures[i] = nullptr;
    host_link.shared_handles[i] = nullptr;
  }
  if (host_link.fence != nullptr) {
    host_link.fence->Release();
  }
  if (host_link.fence_handle != nullptr) {
    CloseHandle(host_link.fence_handle);
  }
  if (host_link.context != nullptr) {
    host_link.context->Release();
  }
  host_link.fence = nullptr;
  host_link.fence_handle = nullptr;
  host_link.context = nullptr;
  host_link.done_value = 0u;
  host_link.steady = false;
  host_link.width = 0u;
  host_link.height = 0u;
}

// Waits for the fence, since the host answers before its fence signal runs on the GPU. Returns S_OK once the fence has
// reached `value` (within `timeout` ms), otherwise the timeout or the error that stopped the wait.
static HRESULT WaitForFenceValue(std::uint64_t value, DWORD timeout) {
  if (host_link.fence == nullptr || host_link.fence->GetCompletedValue() >= value) return S_OK;
  HANDLE completed_event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
  if (completed_event == nullptr) return HRESULT_FROM_WIN32(GetLastError());
  HRESULT result = host_link.fence->SetEventOnCompletion(value, completed_event);
  if (SUCCEEDED(result)) {
    switch (WaitForSingleObject(completed_event, timeout)) {
      case WAIT_OBJECT_0:
        break;
      case WAIT_TIMEOUT:
        result = HRESULT_FROM_WIN32(WAIT_TIMEOUT);
        break;
      default:
        result = HRESULT_FROM_WIN32(GetLastError());
        break;
    }
  }
  CloseHandle(completed_event);
  return result;
}

// Returns the host's status: the running upscaler and its version, or why it failed.
static std::string_view HostStatusText() {
  return {host_link.block->upscaler_status, strnlen(host_link.block->upscaler_status, sizeof(host_link.block->upscaler_status))};
}

// Returns the host's failure and its reason when it wrote one, else `otherwise`.
static std::string HostFailure(std::string_view otherwise) {
  if (host_link.block->host_state != HostState::FAILED) return std::string(otherwise);
  return std::format("the host stopped: {} (0x{:08X})", HostStatusText(), static_cast<std::uint32_t>(host_link.block->host_error));
}

// Reads the host's answer to the pending request, waiting at most `timeout` ms. Returns false when the host did not
// answer or did not evaluate the frame. Anti-aliasing is then off, and a host that did not answer is terminated.
[[nodiscard]] static bool ReadHostAnswer(DWORD timeout) {
  if (!host_link.pending) return true;
  host_link.pending = false;
  const auto start = std::chrono::steady_clock::now();
  const std::array<HANDLE, 2> handles = {host_link.done_event, host_link.host_process};
  const bool answered = WaitForMultipleObjects(static_cast<DWORD>(handles.size()), handles.data(), FALSE, timeout) == WAIT_OBJECT_0
                        && host_link.block->done_value > host_link.done_value;
  const double waited_milliseconds = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
  resolve_state.host_wait_milliseconds += waited_milliseconds;
  resolve_state.host_wait_max_milliseconds = std::max(resolve_state.host_wait_max_milliseconds, waited_milliseconds);
  if (!answered) {
    TerminateProcess(host_link.host_process, 1u);
    TurnOffAntiAliasing(HostFailure("the host did not answer"));
    return false;
  }
  host_link.done_value = host_link.block->done_value;
  const std::string_view host_status = HostStatusText();
  {
    const std::unique_lock lock(upscaler_status.mutex);
    if (upscaler_status.text != host_status) {
      upscaler_status.text = host_status;
    }
  }
  // The host also signals after a failed evaluation, so only a completed frame contains the upscaler's result. A frame
  // that DLSS could not evaluate is not a failure, because the next StartHost switches to FSR.
  if (host_link.block->completed_frame != host_link.block->frame) {
    if (host_link.upscaler != static_cast<float>(Upscaler::DLSS) || host_link.block->dlss_available != 0u) {
      TurnOffAntiAliasing(std::format("the host did not evaluate the frame ({})", host_status));
    }
    return false;
  }
  host_link.steady = true;
  return true;
}

// Starts the host and creates or recreates the shared textures for the scene size. Returns false while the host is
// starting or after a failure.
[[nodiscard]] static bool StartHost(ID3D11DeviceContext* context, std::uint32_t width, std::uint32_t height) {
  if (host_link.block == nullptr) {
    const DWORD process_id = GetCurrentProcessId();
    host_link.mapping = CreateFileMappingW(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE, 0u, sizeof(SharedBlock),
                                           std::format(L"{}{}", SHARED_BLOCK_NAME, process_id).c_str());
    host_link.request_event = CreateEventW(nullptr, FALSE, FALSE, std::format(L"{}{}", REQUEST_EVENT_NAME, process_id).c_str());
    host_link.done_event = CreateEventW(nullptr, FALSE, FALSE, std::format(L"{}{}", DONE_EVENT_NAME, process_id).c_str());
    if (host_link.mapping != nullptr) {
      host_link.block = static_cast<SharedBlock*>(MapViewOfFile(host_link.mapping, FILE_MAP_ALL_ACCESS, 0u, 0u, sizeof(SharedBlock)));
    }
    if (host_link.block == nullptr || host_link.request_event == nullptr || host_link.done_event == nullptr) {
      TurnOffAntiAliasing("cannot create the shared block");
      return false;
    }
    *host_link.block = {
        .protocol_version = PROTOCOL_VERSION,
        .adapter_luid_low = host_link.adapter_luid.LowPart,
        .adapter_luid_high = host_link.adapter_luid.HighPart,
    };

    std::wstring command_line = std::format(L"\"{}\" {}", host_link.host_path, process_id);
    STARTUPINFOW startup_info = {.cb = sizeof(STARTUPINFOW)};
    PROCESS_INFORMATION process_info = {};
    if (CreateProcessW(host_link.host_path.c_str(), command_line.data(), nullptr, nullptr, FALSE, CREATE_NO_WINDOW, nullptr, nullptr, &startup_info, &process_info) == FALSE) {
      const DWORD error = GetLastError();
      TurnOffAntiAliasing(std::format("cannot start renodx-batmanac-dlaa-host64.exe next to the add-on (error {})", error));
      return false;
    }
    CloseHandle(process_info.hThread);
    host_link.host_process = process_info.hProcess;
    host_link.host_started_tick = GetTickCount64();
    reshade::log::message(reshade::log::level::info, "batmanac upscaling: host started");
  }

  if (host_link.block->host_state == HostState::FAILED || WaitForSingleObject(host_link.host_process, 0u) == WAIT_OBJECT_0) {
    TurnOffAntiAliasing(HostFailure("the host exited"));
    return false;
  }
  if (host_link.block->host_state != HostState::READY) {
    // NGX's first initialization can take seconds. A host that is still not ready after 30 s is considered hung.
    constexpr std::uint64_t HOST_READY_MILLISECONDS = 30000u;
    if (GetTickCount64() - host_link.host_started_tick > HOST_READY_MILLISECONDS) {
      TerminateProcess(host_link.host_process, 1u);
      TurnOffAntiAliasing("the host did not become ready within 30 s");
      return false;
    }
    return CountSkip(Skip::HOST_STARTING, 0u);
  }
  if (dlss_available && host_link.block->dlss_available == 0u) {
    dlss_available = false;
    reshade::log::message(reshade::log::level::info, "batmanac upscaling: DLSS cannot run (see renodx-batmanac-dlaa-host64.log); FSR replaces it");
  }
  // The player's choice stays saved, since DLAA may run again on a later device. FSR is used where DLSS cannot run.
  const float used_upscaler = (dlss_available ? upscaler : static_cast<float>(Upscaler::FSR));

  if (host_link.width == width && host_link.height == height && host_link.upscaler == used_upscaler) return true;

  // The host may still be reading the old textures and signaling the old fence.
  if (!ReadHostAnswer(5000u)) return false;
  if (FAILED(WaitForFenceValue(host_link.done_value, 5000u))) {
    TerminateProcess(host_link.host_process, 1u);
    TurnOffAntiAliasing("the host's last frame did not finish");
    return false;
  }
  ReleaseSharedTextures();
  ID3D11Device* device = nullptr;
  context->GetDevice(&device);
  constexpr std::array<DXGI_FORMAT, SHARED_TEXTURE_COUNT> FORMATS = {
      DXGI_FORMAT_R16G16B16A16_FLOAT, DXGI_FORMAT_R32_FLOAT, DXGI_FORMAT_R16G16_FLOAT, DXGI_FORMAT_R16_UNORM, DXGI_FORMAT_R16G16B16A16_FLOAT,
      DXGI_FORMAT_R8_UNORM};
  const std::uint32_t generation = host_link.block->texture_generation + 1u;
  bool created = true;
  for (std::uint32_t i = 0u; i < SHARED_TEXTURE_COUNT && created; ++i) {
    const D3D11_TEXTURE2D_DESC desc = {
        .Width = width,
        .Height = height,
        .MipLevels = 1u,
        .ArraySize = 1u,
        .Format = FORMATS[i],
        .SampleDesc = {.Count = 1u},
        .Usage = D3D11_USAGE_DEFAULT,
        .BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS,
        .MiscFlags = D3D11_RESOURCE_MISC_SHARED | D3D11_RESOURCE_MISC_SHARED_NTHANDLE,
    };
    IDXGIResource1* dxgi_resource = nullptr;
    const std::wstring name = std::format(L"{}{}_{}_{}", SHARED_TEXTURE_NAME_PREFIX, SHARED_TEXTURE_NAMES[i], GetCurrentProcessId(), generation);
    created = SUCCEEDED(device->CreateTexture2D(&desc, nullptr, &host_link.textures[i]))
              && SUCCEEDED(host_link.textures[i]->QueryInterface(IID_PPV_ARGS(&dxgi_resource)))
              && SUCCEEDED(dxgi_resource->CreateSharedHandle(nullptr, DXGI_SHARED_RESOURCE_READ | DXGI_SHARED_RESOURCE_WRITE, name.c_str(), &host_link.shared_handles[i]));
    if (dxgi_resource != nullptr) {
      dxgi_resource->Release();
    }
  }
  created = created
            && SUCCEEDED(device->CreateUnorderedAccessView(host_link.textures[static_cast<std::uint32_t>(SharedTexture::COLOR)], nullptr, &host_link.color_uav))
            && SUCCEEDED(device->CreateUnorderedAccessView(host_link.textures[static_cast<std::uint32_t>(SharedTexture::DEPTH)], nullptr, &host_link.depth_uav))
            && SUCCEEDED(device->CreateUnorderedAccessView(host_link.textures[static_cast<std::uint32_t>(SharedTexture::MOTION_VECTORS)], nullptr, &host_link.motion_vector_uav))
            && SUCCEEDED(device->CreateUnorderedAccessView(host_link.textures[static_cast<std::uint32_t>(SharedTexture::BIAS_CURRENT_COLOR_MASK)], nullptr, &host_link.bias_mask_uav))
            && SUCCEEDED(device->CreateShaderResourceView(host_link.textures[static_cast<std::uint32_t>(SharedTexture::OUTPUT)], nullptr, &host_link.output_srv))
            && SUCCEEDED(device->CreateUnorderedAccessView(host_link.textures[static_cast<std::uint32_t>(SharedTexture::TRANSPARENCY_AND_COMPOSITION)], nullptr,
                                                           &host_link.transparency_composition_uav))
            && SUCCEEDED(device->CreateShaderResourceView(host_link.textures[static_cast<std::uint32_t>(SharedTexture::MOTION_VECTORS)], nullptr, &host_link.motion_vector_srv))
            && SUCCEEDED(device->CreateShaderResourceView(host_link.textures[static_cast<std::uint32_t>(SharedTexture::DEPTH)], nullptr, &host_link.depth_srv));
  // Create the fence. It is shared by name, which the host's FSR device uses to open it, and duplicated into the host.
  ID3D11Device5* device5 = nullptr;
  HANDLE host_fence_handle = nullptr;
  created = created && SUCCEEDED(device->QueryInterface(IID_PPV_ARGS(&device5)))
            && SUCCEEDED(device5->CreateFence(0u, D3D11_FENCE_FLAG_SHARED, IID_PPV_ARGS(&host_link.fence)))
            && SUCCEEDED(host_link.fence->CreateSharedHandle(nullptr, GENERIC_ALL, std::format(L"{}{}_{}", SHARED_FENCE_NAME_PREFIX, GetCurrentProcessId(), generation).c_str(),
                                                             &host_link.fence_handle))
            && DuplicateHandle(GetCurrentProcess(), host_link.fence_handle, host_link.host_process, &host_fence_handle, 0u, FALSE, DUPLICATE_SAME_ACCESS) != FALSE
            && SUCCEEDED(context->QueryInterface(IID_PPV_ARGS(&host_link.context)));
  if (device5 != nullptr) {
    device5->Release();
  }
  device->Release();
  if (!created) {
    if (host_fence_handle != nullptr) {
      DuplicateHandle(host_link.host_process, host_fence_handle, nullptr, nullptr, 0u, FALSE, DUPLICATE_CLOSE_SOURCE);
    }
    ReleaseSharedTextures();
    TurnOffAntiAliasing("cannot create the shared textures");
    return false;
  }
  host_link.width = width;
  host_link.height = height;
  host_link.upscaler = used_upscaler;
  host_link.block->width = width;
  host_link.block->height = height;
  host_link.block->upscaler = static_cast<Upscaler>(used_upscaler);
  host_link.block->fence_handle = reinterpret_cast<std::uintptr_t>(host_fence_handle);
  host_link.block->texture_generation = generation;
  reshade::log::message(reshade::log::level::info, std::format("batmanac upscaling: shared textures {}x{} for upscaler {}, generation {}", width, height, used_upscaler, generation).c_str());
  return true;
}

// Runs one frame: writes the inputs (prepare), passes them to the host, then composites the output (composite) after
// the GPU has waited for it. Returns false when the exchange failed, and the scene then stays as the game drew it.
// The answer is normally read at the next request. The first request after new textures or a DLSS preset change waits
// for it, since the host creates its DLSS feature then.
template <typename Prepare, typename Composite>
[[nodiscard]] static bool RunUpscaler(const ViewMatrices& view, bool history_valid, const Prepare& prepare, const Composite& composite) {
  constexpr DWORD ANSWER_TIMEOUT_MILLISECONDS = 5000u;
  if (!ReadHostAnswer(ANSWER_TIMEOUT_MILLISECONDS)) return false;
  const bool steady = host_link.steady && (host_link.upscaler != static_cast<float>(Upscaler::DLSS) || host_link.steady_preset == dlss_preset);
  prepare();
  const std::uint64_t request_value = host_link.done_value + 1u;
  if (FAILED(host_link.context->Signal(host_link.fence, request_value))) {
    TurnOffAntiAliasing("cannot signal the host");
    return false;
  }
  host_link.context->Flush();

  host_link.block->jitter_x = view.jitter_pixels[0];
  host_link.block->jitter_y = view.jitter_pixels[1];
  // The projection's z, P[2][2] + P[3][2] / w, is 0 at the near plane.
  host_link.block->camera_near = -view.projection_matrix.m[14] / view.projection_matrix.m[10];
  host_link.block->camera_vertical_fov = 2.f * std::atan(1.f / view.projection_matrix.m[5]);
  host_link.block->sharpening = (fsr_sharpening != 0.f ? 1u : 0u);
  host_link.block->sharpness = fsr_sharpness;
  host_link.block->motion_vector_scale_x = 1.f;
  host_link.block->motion_vector_scale_y = 1.f;
  host_link.block->reset = (history_valid ? 0u : 1u);
  host_link.block->preset = static_cast<std::uint32_t>(dlss_preset);
  host_link.block->request_value = request_value;
  ++host_link.block->frame;
  host_link.pending = true;
  host_link.steady_preset = dlss_preset;
  SetEvent(host_link.request_event);
  // A host that has exited cannot answer a request, so do not issue a GPU wait.
  if (WaitForSingleObject(host_link.host_process, 0u) == WAIT_OBJECT_0) {
    host_link.pending = false;
    TurnOffAntiAliasing(HostFailure("the host exited"));
    return false;
  }
  if (!steady && !ReadHostAnswer(ANSWER_TIMEOUT_MILLISECONDS)) return false;
  if (FAILED(host_link.context->Wait(host_link.fence, request_value + 1u))) {
    TurnOffAntiAliasing("cannot wait for the host");
    return false;
  }
  composite();
  return true;
}

}  // namespace batmanac::upscaling
