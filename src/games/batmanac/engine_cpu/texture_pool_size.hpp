/*
 * Copyright (C) 2026 boostedwarr
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <algorithm>
#include <cstdint>

namespace batmanac::engine_cpu {

// [TextureStreaming] PoolSize of BmEngine.ini, in MiB. The engine shifts it left by 20 bits into a signed 32-bit byte
// count in two places, so 2048 turns negative and 4096 turns into 0.
constexpr std::int32_t MAX_TEXTURE_POOL_MIB = 2000;
// Limits of the size that replaces an overflowing one. The upper limit leaves address space to the 32-bit game.
constexpr std::int32_t MIN_SAFE_TEXTURE_POOL_MIB = 512;
constexpr std::int32_t MAX_SAFE_TEXTURE_POOL_MIB = 1536;

// Returns half of the GPU's local memory within the limits above, or the upper limit when that memory is unknown (0).
[[nodiscard]] constexpr std::int32_t SafeTexturePoolSize(std::uint64_t local_vram_mib) {
  if (local_vram_mib == 0u) return MAX_SAFE_TEXTURE_POOL_MIB;
  // Clamp before the cast, so no 64-bit size is cut off.
  return static_cast<std::int32_t>(std::clamp<std::uint64_t>(local_vram_mib / 2u, MIN_SAFE_TEXTURE_POOL_MIB, MAX_SAFE_TEXTURE_POOL_MIB));
}

// Returns a pool size whose byte count stays positive. Sizes from 1 to MAX_TEXTURE_POOL_MIB are returned unchanged.
[[nodiscard]] constexpr std::int32_t ClampTexturePoolSize(std::int32_t mebibytes, std::uint64_t local_vram_mib) {
  return (mebibytes >= 1 && mebibytes <= MAX_TEXTURE_POOL_MIB ? mebibytes : SafeTexturePoolSize(local_vram_mib));
}

}  // namespace batmanac::engine_cpu
