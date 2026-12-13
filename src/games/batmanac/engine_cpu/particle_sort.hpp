/*
 * Copyright (C) 2026 boostedwarr
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

namespace batmanac::engine_cpu {

// One entry of the engine's sprite particle sort: a particle index and the float it is sorted by.
struct ParticleOrder {
  std::int32_t particle_index;
  float key;
};

// Orders the entries by key, largest first, as the engine's comparison does; equal keys, -0.0 and +0.0 included,
// keep their input order. Returns false with the entries untouched when a key is NaN. Grows the scratch buffer to the
// entry count.
[[nodiscard]] inline bool SortByKeyDescending(std::span<ParticleOrder> entries, std::vector<ParticleOrder>* scratch) {
  constexpr std::uint32_t SIGN_BIT = 0x80000000u;
  constexpr std::uint32_t INFINITY_BITS = 0x7F800000u;
  constexpr std::size_t DIGIT_COUNT = 4u;
  // Unsigned and ascending for descending floats: a negative key keeps its bits, a positive key has them inverted
  // below the sign bit, and -0.0 counts as +0.0.
  const auto radix_key = [](float key) {
    const std::uint32_t bits = std::bit_cast<std::uint32_t>(key);
    if (bits == SIGN_BIT) return ~SIGN_BIT;
    return ((bits & SIGN_BIT) != 0u ? bits : (~bits & ~SIGN_BIT));
  };
  const auto digit_of = [](std::uint32_t radix, std::size_t digit) { return (radix >> (8u * digit)) & 0xFFu; };

  std::array<std::array<std::uint32_t, 256>, DIGIT_COUNT> digit_counts = {};
  for (const ParticleOrder& entry : entries) {
    if ((std::bit_cast<std::uint32_t>(entry.key) & ~SIGN_BIT) > INFINITY_BITS) return false;
    const std::uint32_t radix = radix_key(entry.key);
    for (std::size_t digit = 0u; digit < DIGIT_COUNT; ++digit) {
      ++digit_counts[digit][digit_of(radix, digit)];
    }
  }
  if (entries.empty()) return true;

  scratch->resize(entries.size());
  std::span<ParticleOrder> source = entries;
  std::span<ParticleOrder> destination = *scratch;
  for (std::size_t digit = 0u; digit < DIGIT_COUNT; ++digit) {
    std::array<std::uint32_t, 256>& counts = digit_counts[digit];
    // A digit every entry shares leaves the order as it is.
    if (counts[digit_of(radix_key(source.front().key), digit)] == entries.size()) continue;
    std::uint32_t next_slot = 0u;
    for (std::uint32_t& count : counts) {
      next_slot += std::exchange(count, next_slot);
    }
    for (const ParticleOrder& entry : source) {
      destination[counts[digit_of(radix_key(entry.key), digit)]++] = entry;
    }
    std::swap(source, destination);
  }
  if (source.data() != entries.data()) {
    std::copy(source.begin(), source.end(), entries.begin());
  }
  return true;
}

}  // namespace batmanac::engine_cpu
