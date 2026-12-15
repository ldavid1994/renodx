/*
 * Copyright (C) 2026 boostedwarr
 * SPDX-License-Identifier: MIT
 */

#ifndef SRC_GAMES_BATMANAC_UPSCALING_HOST_PROTOCOL_H_
#define SRC_GAMES_BATMANAC_UPSCALING_HOST_PROTOCOL_H_

#include <cstddef>
#include <cstdint>

// Shared between the add-on (32-bit game process) and the 64-bit upscaler host, because NVIDIA DLSS ships only for x64.
// Use only fixed-width fields, so that both see the same layout.
namespace batmanac::upscaling {

inline constexpr std::uint32_t PROTOCOL_VERSION = 6u;

enum class HostState : std::uint32_t {
  STARTING = 0u,
  READY = 1u,
  FAILED = 2u,
};

// The upscaler that evaluates the frame: NVIDIA DLAA on the host's D3D11 device, or AMD FSR on a D3D12 device that the
// host creates on demand.
enum class Upscaler : std::uint32_t {
  DLSS = 0u,
  FSR = 1u,
};

enum class SharedTexture : std::uint32_t {
  COLOR = 0u,
  DEPTH = 1u,
  MOTION_VECTORS = 2u,
  BIAS_CURRENT_COLOR_MASK = 3u,
  OUTPUT = 4u,
  // FSR's transparency & composition mask. DLSS has no such input.
  TRANSPARENCY_AND_COMPOSITION = 5u,
};
inline constexpr std::uint32_t SHARED_TEXTURE_COUNT = 6u;
inline constexpr const wchar_t* SHARED_TEXTURE_NAMES[SHARED_TEXTURE_COUNT] = {L"color", L"depth", L"motion", L"bias", L"output", L"composition"};

// A shared fence orders access to the textures. The add-on signals a request's value (odd) once its inputs are written.
// The host waits for it on its GPU, evaluates, and signals the next value (even). The add-on's GPU waits for that value
// before reading the output.
struct SharedBlock {
  std::uint32_t protocol_version;
  // Written by the add-on.
  std::uint32_t adapter_luid_low;
  std::int32_t adapter_luid_high;
  // Incremented when the shared textures are recreated. Part of their names.
  std::uint32_t texture_generation;
  std::uint32_t width;
  std::uint32_t height;
  // Incremented once per frame to evaluate.
  std::uint32_t frame;
  // Image shift caused by this frame's jitter, in pixels (x right, y down).
  float jitter_x;
  float jitter_y;
  float motion_vector_scale_x;
  float motion_vector_scale_y;
  std::uint32_t reset;
  std::uint32_t preset;
  // Set with each texture generation.
  Upscaler upscaler;
  // FSR's camera: the near plane in view units (the depth has an infinite far plane) and the vertical field of view in
  // radians.
  float camera_near;
  float camera_vertical_fov;
  // FSR's RCAS sharpening pass (1 for on, 0 for off) and its strength, from 0 (lightest) to 1.
  std::uint32_t sharpening;
  float sharpness;
  // The fence's handle in the host's process, duplicated there with each texture generation.
  std::uint64_t fence_handle;
  // The value that the add-on signaled for this frame.
  std::uint64_t request_value;
  // Written by the host.
  HostState host_state;
  std::int32_t host_error;
  std::uint32_t completed_frame;
  // 1 while DLSS can run, set before the host is ready. 0 once it cannot (no DLSS on this GPU or driver, or its feature
  // failed). DLSS requests are then answered without an evaluation, and the add-on switches to FSR.
  std::uint32_t dlss_available;
  // The value that the host signaled after this frame's work, whether or not it succeeded.
  std::uint64_t done_value;
  // The upscaler and version used for the current texture generation, null-terminated. Set before the host's first
  // answer.
  char upscaler_status[64];
};
static_assert(sizeof(SharedBlock) == 176u && offsetof(SharedBlock, fence_handle) == 72u && offsetof(SharedBlock, done_value) == 104u,
              "the add-on and the 64-bit host must see the same SharedBlock layout");

// Prefixes of kernel object names. The game's process id is appended, and for textures also the generation.
inline constexpr const wchar_t* SHARED_BLOCK_NAME = L"Local\\batmanac_upscaling_block_";
inline constexpr const wchar_t* REQUEST_EVENT_NAME = L"Local\\batmanac_upscaling_request_";
inline constexpr const wchar_t* DONE_EVENT_NAME = L"Local\\batmanac_upscaling_done_";
inline constexpr const wchar_t* SHARED_FENCE_NAME_PREFIX = L"Local\\batmanac_upscaling_fence_";
inline constexpr const wchar_t* SHARED_TEXTURE_NAME_PREFIX = L"Local\\batmanac_upscaling_";
inline constexpr const wchar_t* HOST_EXECUTABLE = L"renodx-batmanac-dlaa-host64.exe";

}  // namespace batmanac::upscaling

#endif  // SRC_GAMES_BATMANAC_UPSCALING_HOST_PROTOCOL_H_
