/*
 * Copyright (C) 2026 boostedwarr
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <utility>

namespace batmanac::engine_cpu {

// An entry of the UE3 GPixelFormats table.
struct PixelFormatInfo {
  std::uint32_t unknown_0[3];
  std::uint32_t block_size_x;
  std::uint32_t block_size_y;
  std::uint32_t unknown_14;
  std::uint32_t block_bytes;
  std::uint32_t unknown_1c[2];
};
static_assert(sizeof(PixelFormatInfo) == 0x24u);
static_assert(offsetof(PixelFormatInfo, block_size_x) == 0x0Cu);
static_assert(offsetof(PixelFormatInfo, block_bytes) == 0x18u);

// A mip's size in texels and its tightly packed size in bytes.
struct MipLayout {
  std::uint32_t width;
  std::uint32_t height;
  std::uint32_t row_pitch;
  std::uint32_t total_bytes;
};

// Returns no layout for a format without a block size, or when the byte count does not fit in 32 bits.
[[nodiscard]] inline std::optional<MipLayout> ComputeMipLayout(std::uint32_t size_x, std::uint32_t size_y, std::uint32_t mip,
                                                               const PixelFormatInfo& format) {
  if (format.block_size_x == 0u || format.block_size_y == 0u || format.block_bytes == 0u) return std::nullopt;
  // A mip smaller than a block still takes a whole block.
  const std::uint32_t width = (std::max)(size_x >> mip, format.block_size_x);
  const std::uint32_t height = (std::max)(size_y >> mip, format.block_size_y);
  const std::uint64_t blocks_x = (std::uint64_t{width} + format.block_size_x - 1u) / format.block_size_x;
  const std::uint64_t blocks_y = (std::uint64_t{height} + format.block_size_y - 1u) / format.block_size_y;
  constexpr std::uint64_t MAX_BYTES = (std::numeric_limits<std::uint32_t>::max)();
  const std::uint64_t row_pitch = blocks_x * format.block_bytes;
  if (row_pitch > MAX_BYTES / blocks_y) return std::nullopt;
  return MipLayout{
      .width = width,
      .height = height,
      .row_pitch = static_cast<std::uint32_t>(row_pitch),
      .total_bytes = static_cast<std::uint32_t>(row_pitch * blocks_y),
  };
}

// Swaps the red and blue bytes of every texel of a 4-byte format.
inline void SwapRedAndBlue(std::byte* data, const MipLayout& layout) {
  for (std::uint32_t y = 0u; y < layout.height; ++y) {
    std::byte* texel = data + (std::size_t{y} * layout.row_pitch);
    for (std::uint32_t x = 0u; x < layout.width; ++x, texel += 4) {
      std::swap(texel[0], texel[2]);
    }
  }
}

struct UploadBuffer {
  std::unique_ptr<std::byte[]> bytes;
  std::size_t capacity = 0u;
};

// Keeps released upload buffers for reuse. The idle buffers are capped in count and in total bytes.
class TextureUploadPool {
 public:
  static constexpr std::size_t MAX_IDLE_BYTES = 16u * 1024u * 1024u;
  static constexpr std::size_t MAX_IDLE_BUFFERS = 16u;

  // Returns the smallest idle buffer that fits, or a new one. The contents are uninitialized. Throws std::bad_alloc.
  [[nodiscard]] UploadBuffer Acquire(std::size_t size) {
    std::size_t best = idle_count;
    for (std::size_t i = 0u; i < idle_count; ++i) {
      if (idle[i].capacity >= size && (best == idle_count || idle[i].capacity < idle[best].capacity)) {
        best = i;
      }
    }
    if (best != idle_count) return TakeIdle(best);
    return {.bytes = std::make_unique_for_overwrite<std::byte[]>(size), .capacity = size};
  }

  // Frees the longest idle buffers to make room, or the buffer itself when it is larger than the byte cap.
  void Release(UploadBuffer buffer) {
    if (buffer.capacity > MAX_IDLE_BYTES) return;
    while (idle_count == MAX_IDLE_BUFFERS || idle_bytes + buffer.capacity > MAX_IDLE_BYTES) {
      TakeIdle(0u);
    }
    idle_bytes += buffer.capacity;
    idle[idle_count++] = std::move(buffer);
  }

  void Clear() {
    while (idle_count != 0u) {
      TakeIdle(0u);
    }
  }

  [[nodiscard]] std::size_t IdleBytes() const { return idle_bytes; }

 private:
  UploadBuffer TakeIdle(std::size_t index) {
    UploadBuffer buffer = std::move(idle[index]);
    std::move(idle.begin() + index + 1u, idle.begin() + idle_count, idle.begin() + index);
    --idle_count;
    idle_bytes -= buffer.capacity;
    return buffer;
  }

  // In release order, oldest first.
  std::array<UploadBuffer, MAX_IDLE_BUFFERS> idle;
  std::size_t idle_count = 0u;
  std::size_t idle_bytes = 0u;
};

}  // namespace batmanac::engine_cpu
