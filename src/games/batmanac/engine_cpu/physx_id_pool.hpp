/*
 * Copyright (C) 2026 boostedwarr
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <Windows.h>

#include <immintrin.h>
#include <intrin.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

// Clang compiles vector intrinsics only in functions that name their instruction set. MSVC accepts them everywhere.
#if defined(__clang__)
#define BATMANAC_TARGET(instruction_set) __attribute__((target(instruction_set)))
#else
#define BATMANAC_TARGET(instruction_set)
#endif

namespace batmanac::engine_cpu {

// PhysX 2.8 IDPool in PhysXCore.dll: the next unused ID and the array of freed IDs, in no order.
struct PhysxIdPool {
  std::uint32_t next_id;
  std::uint32_t* free_begin;
  std::uint32_t* free_end;
};

// IDPool::getNewID in NVIDIA's PhysX engine builds and in the DLL of the game folder. Neither holds an address, so the
// bytes do not depend on where the DLL is loaded.
constexpr std::array<std::uint8_t, 92> PHYSX_GET_NEW_ID_BYTES_ENGINE = {
    0x55, 0x8B, 0xEC, 0x56, 0x8B, 0x75, 0x08, 0x8B, 0x56, 0x08, 0x2B, 0x56, 0x04, 0xC1, 0xFA, 0x02, 0x85, 0xD2, 0x74, 0x3C, 0x53, 0x33, 0xDB,
    0x57, 0x8B, 0x7E, 0x04, 0x8B, 0x07, 0x8D, 0x4B, 0x01, 0x3B, 0xD1, 0x76, 0x13, 0x8B, 0x34, 0x8F, 0x3B, 0xF0, 0x73, 0x04, 0x8B, 0xC6, 0x8B,
    0xD9, 0x41, 0x3B, 0xCA, 0x72, 0xF0, 0x8B, 0x75, 0x08, 0x4A, 0x3B, 0xDA, 0x74, 0x09, 0x8B, 0x4E, 0x08, 0x8B, 0x51, 0xFC, 0x89, 0x14, 0x9F,
    0x83, 0x46, 0x08, 0xFC, 0x5F, 0x5B, 0x5E, 0x5D, 0xC2, 0x04, 0x00, 0x8B, 0x06, 0x8D, 0x48, 0x01, 0x89, 0x0E, 0x5E, 0x5D, 0xC2, 0x04, 0x00};
constexpr std::array<std::uint8_t, 89> PHYSX_GET_NEW_ID_BYTES_GAME = {
    0x55, 0x8B, 0x6C, 0x24, 0x08, 0x8B, 0x55, 0x08, 0x2B, 0x55, 0x04, 0xC1, 0xFA, 0x02, 0x85, 0xD2, 0x74, 0x3A, 0x53, 0x33, 0xDB, 0x57, 0x8B,
    0x7D, 0x04, 0x8B, 0x07, 0x8D, 0x4B, 0x01, 0x3B, 0xD1, 0x76, 0x12, 0x56, 0x8B, 0x34, 0x8F, 0x3B, 0xF0, 0x73, 0x04, 0x8B, 0xC6, 0x8B, 0xD9,
    0x41, 0x3B, 0xCA, 0x72, 0xF0, 0x5E, 0x4A, 0x3B, 0xDA, 0x74, 0x09, 0x8B, 0x4D, 0x08, 0x8B, 0x51, 0xFC, 0x89, 0x14, 0x9F, 0x83, 0x45, 0x08,
    0xFC, 0x5F, 0x5B, 0x5D, 0xC2, 0x04, 0x00, 0x8B, 0x45, 0x00, 0x8D, 0x48, 0x01, 0x89, 0x4D, 0x00, 0x5D, 0xC2, 0x04, 0x00};

// Returns every copy of IDPool::getNewID in a code section.
[[nodiscard]] inline std::vector<std::uint8_t*> FindPhysxGetNewId(std::span<std::uint8_t> code) {
  std::vector<std::uint8_t*> matches;
  const auto search = [&](std::span<const std::uint8_t> body) {
    const std::boyer_moore_horspool_searcher searcher(body.data(), body.data() + body.size());
    std::uint8_t* const end = code.data() + code.size();
    for (std::uint8_t* match = std::search(code.data(), end, searcher); match != end; match = std::search(match + 1, end, searcher)) {
      matches.push_back(match);
    }
  };
  search(PHYSX_GET_NEW_ID_BYTES_ENGINE);
  search(PHYSX_GET_NEW_ID_BYTES_GAME);
  return matches;
}

// Returns the first index of the lowest ID. The count is at least 1.
using FindLowestIdFunction = std::size_t (*)(const std::uint32_t* ids, std::size_t count);

// Continues a search at index first, with the lowest ID so far at index lowest.
[[nodiscard]] inline std::size_t ContinueLowestId(const std::uint32_t* ids, std::size_t first, std::size_t count, std::size_t lowest) {
  for (std::size_t index = first; index < count; ++index) {
    if (ids[index] < ids[lowest]) {
      lowest = index;
    }
  }
  return lowest;
}

[[nodiscard]] inline std::size_t FindLowestIdScalar(const std::uint32_t* ids, std::size_t count) {
  return ContinueLowestId(ids, 1u, count, 0u);
}

// The vector searches read the IDs in blocks. Each lane keeps its lowest ID and the start of the first block that held
// it. Returns the lowest ID of all lanes and the start of the first block that holds it.
template <std::size_t LANES>
[[nodiscard]] std::pair<std::uint32_t, std::uint32_t> FindLowestBlock(const std::array<std::uint32_t, LANES>& lane_ids,
                                                                      const std::array<std::uint32_t, LANES>& lane_blocks) {
  // Ordered by ID, then by block.
  std::uint64_t lowest = UINT64_MAX;
  for (std::size_t lane = 0u; lane < LANES; ++lane) {
    lowest = std::min(lowest, (std::uint64_t{lane_ids[lane]} << 32u) | lane_blocks[lane]);
  }
  return {static_cast<std::uint32_t>(lowest >> 32u), static_cast<std::uint32_t>(lowest)};
}

[[nodiscard]] BATMANAC_TARGET("sse4.1") inline std::size_t FindLowestIdSse41(const std::uint32_t* ids, std::size_t count) {
  constexpr std::size_t BLOCK_IDS = 16u;
  const std::size_t blocks_end = count - (count % BLOCK_IDS);
  if (blocks_end == 0u) return FindLowestIdScalar(ids, count);
  __m128i lowest_ids = _mm_set1_epi32(-1);
  __m128i lowest_blocks = _mm_setzero_si128();
  __m128i block = _mm_setzero_si128();
  const __m128i block_size = _mm_set1_epi32(BLOCK_IDS);
  for (std::size_t index = 0u; index < blocks_end; index += BLOCK_IDS) {
    const auto* vectors = reinterpret_cast<const __m128i*>(ids + index);
    const __m128i first_half = _mm_min_epu32(_mm_loadu_si128(vectors), _mm_loadu_si128(vectors + 1));
    const __m128i second_half = _mm_min_epu32(_mm_loadu_si128(vectors + 2), _mm_loadu_si128(vectors + 3));
    const __m128i merged_ids = _mm_min_epu32(lowest_ids, _mm_min_epu32(first_half, second_half));
    const __m128i unchanged = _mm_cmpeq_epi32(merged_ids, lowest_ids);
    lowest_blocks = _mm_blendv_epi8(block, lowest_blocks, unchanged);
    lowest_ids = merged_ids;
    block = _mm_add_epi32(block, block_size);
  }
  std::array<std::uint32_t, 4> lane_ids;
  std::array<std::uint32_t, 4> lane_blocks;
  _mm_storeu_si128(reinterpret_cast<__m128i*>(lane_ids.data()), lowest_ids);
  _mm_storeu_si128(reinterpret_cast<__m128i*>(lane_blocks.data()), lowest_blocks);
  const auto [lowest_id, lowest_block] = FindLowestBlock(lane_ids, lane_blocks);
  const __m128i wanted = _mm_set1_epi32(static_cast<int>(lowest_id));
  const auto* vectors = reinterpret_cast<const __m128i*>(ids + lowest_block);
  // One bit for each ID of the block.
  unsigned int equal_ids = 0u;
  for (unsigned int vector = 0u; vector < 4u; ++vector) {
    const __m128i equal = _mm_cmpeq_epi32(_mm_loadu_si128(vectors + vector), wanted);
    equal_ids |= static_cast<unsigned int>(_mm_movemask_ps(_mm_castsi128_ps(equal))) << (4u * vector);
  }
  return ContinueLowestId(ids, blocks_end, count, lowest_block + static_cast<std::size_t>(std::countr_zero(equal_ids)));
}

[[nodiscard]] BATMANAC_TARGET("avx2") inline std::size_t FindLowestIdAvx2(const std::uint32_t* ids, std::size_t count) {
  constexpr std::size_t BLOCK_IDS = 32u;
  const std::size_t blocks_end = count - (count % BLOCK_IDS);
  if (blocks_end == 0u) return FindLowestIdScalar(ids, count);
  __m256i lowest_ids = _mm256_set1_epi32(-1);
  __m256i lowest_blocks = _mm256_setzero_si256();
  __m256i block = _mm256_setzero_si256();
  const __m256i block_size = _mm256_set1_epi32(BLOCK_IDS);
  for (std::size_t index = 0u; index < blocks_end; index += BLOCK_IDS) {
    const auto* vectors = reinterpret_cast<const __m256i*>(ids + index);
    const __m256i first_half = _mm256_min_epu32(_mm256_loadu_si256(vectors), _mm256_loadu_si256(vectors + 1));
    const __m256i second_half = _mm256_min_epu32(_mm256_loadu_si256(vectors + 2), _mm256_loadu_si256(vectors + 3));
    const __m256i merged_ids = _mm256_min_epu32(lowest_ids, _mm256_min_epu32(first_half, second_half));
    const __m256i unchanged = _mm256_cmpeq_epi32(merged_ids, lowest_ids);
    lowest_blocks = _mm256_blendv_epi8(block, lowest_blocks, unchanged);
    lowest_ids = merged_ids;
    block = _mm256_add_epi32(block, block_size);
  }
  std::array<std::uint32_t, 8> lane_ids;
  std::array<std::uint32_t, 8> lane_blocks;
  _mm256_storeu_si256(reinterpret_cast<__m256i*>(lane_ids.data()), lowest_ids);
  _mm256_storeu_si256(reinterpret_cast<__m256i*>(lane_blocks.data()), lowest_blocks);
  const auto [lowest_id, lowest_block] = FindLowestBlock(lane_ids, lane_blocks);
  const __m256i wanted = _mm256_set1_epi32(static_cast<int>(lowest_id));
  const auto* vectors = reinterpret_cast<const __m256i*>(ids + lowest_block);
  // One bit for each ID of the block.
  unsigned int equal_ids = 0u;
  for (unsigned int vector = 0u; vector < 4u; ++vector) {
    const __m256i equal = _mm256_cmpeq_epi32(_mm256_loadu_si256(vectors + vector), wanted);
    equal_ids |= static_cast<unsigned int>(_mm256_movemask_ps(_mm256_castsi256_ps(equal))) << (8u * vector);
  }
  // PhysXCore.dll uses SSE instructions, which are slow while the upper register halves are in use.
  _mm256_zeroupper();
  return ContinueLowestId(ids, blocks_end, count, lowest_block + static_cast<std::size_t>(std::countr_zero(equal_ids)));
}

struct IdSearch {
  std::string_view name;
  FindLowestIdFunction find_lowest;
};

// Returns the searches that this CPU and Windows support, fastest first.
[[nodiscard]] inline std::vector<IdSearch> SupportedIdSearches() {
  constexpr int SSE41_BIT = 1 << 19;
  constexpr int AVX_BIT = 1 << 28;
  constexpr int AVX2_BIT = 1 << 5;
  std::vector<IdSearch> searches;
  // Registers in the order eax, ebx, ecx, edx. Leaf 0 returns the highest leaf.
  std::array<int, 4> highest = {};
  std::array<int, 4> features = {};
  std::array<int, 4> extended_features = {};
  __cpuid(highest.data(), 0);
  __cpuid(features.data(), 1);
  if (highest[0] >= 7) {
    __cpuidex(extended_features.data(), 7, 0);
  }
  // Windows saves the upper register halves on a thread switch only when it enabled them.
  const bool avx_enabled = (GetEnabledXStateFeatures() & XSTATE_MASK_AVX) != 0u;
  if (avx_enabled && (features[2] & AVX_BIT) != 0 && (extended_features[1] & AVX2_BIT) != 0) {
    searches.push_back({.name = "AVX2", .find_lowest = &FindLowestIdAvx2});
  }
  if ((features[2] & SSE41_BIT) != 0) {
    searches.push_back({.name = "SSE4.1", .find_lowest = &FindLowestIdSse41});
  }
  searches.push_back({.name = "scalar", .find_lowest = &FindLowestIdScalar});
  return searches;
}

// IDPool::getNewID: removes and returns the lowest freed ID, or returns the next unused one when none is freed. The
// last freed ID moves into the gap, so the array keeps the order that PhysX would leave.
[[nodiscard]] inline std::uint32_t TakeId(PhysxIdPool* pool, FindLowestIdFunction find_lowest) {
  const auto count = static_cast<std::size_t>(pool->free_end - pool->free_begin);
  if (count == 0u) return pool->next_id++;
  std::uint32_t& lowest = pool->free_begin[find_lowest(pool->free_begin, count)];
  const std::uint32_t id = lowest;
  --pool->free_end;
  lowest = *pool->free_end;
  return id;
}

}  // namespace batmanac::engine_cpu

#undef BATMANAC_TARGET
