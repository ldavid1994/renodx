/*
 * Copyright (C) 2026 boostedwarr
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <immintrin.h>

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>

namespace batmanac::engine_cpu {

// The UE3 FRingBuffer that carries commands to the render thread. The writer advances write_pointer, and only the
// render thread advances read_pointer. The ring is empty when both are equal.
struct RenderRing {
  std::byte* data_start;
  std::byte* data_end;
  std::byte* write_pointer;
  std::int32_t is_writing;
  std::byte* read_pointer;
  std::uint32_t alignment;
  void* data_written_event;
};
static_assert(sizeof(void*) != 4u || offsetof(RenderRing, write_pointer) == 0x08u);
static_assert(sizeof(void*) != 4u || offsetof(RenderRing, read_pointer) == 0x10u);
static_assert(sizeof(void*) != 4u || offsetof(RenderRing, data_written_event) == 0x18u);

// How long the render thread polls an empty ring before it sleeps on the event.
constexpr std::chrono::microseconds RING_SPIN_TIME{100};
// Ring polls between two clock reads.
constexpr std::int32_t RING_POLLS_PER_CLOCK_READ = 64;

// Called by the render thread. Returns true once the ring has data, or the result of kernel_wait when it sleeps.
template <typename KernelWait>
[[nodiscard]] bool WaitForRingData(RenderRing* ring, std::atomic<bool>* reader_sleeping, const KernelWait& kernel_wait) {
  const auto has_data = [ring](std::memory_order order) {
    return std::atomic_ref(ring->write_pointer).load(order) != std::atomic_ref(ring->read_pointer).load(std::memory_order_relaxed);
  };
  const auto spin_end = std::chrono::steady_clock::now() + RING_SPIN_TIME;
  do {
    for (std::int32_t poll = 0; poll < RING_POLLS_PER_CLOCK_READ; ++poll) {
      if (has_data(std::memory_order_acquire)) return true;
      _mm_pause();
    }
  } while (std::chrono::steady_clock::now() < spin_end);

  // Publish the sleep before the last check. The writer stores write_pointer before it reads the flag, so at least one
  // side sees the other.
  reader_sleeping->store(true, std::memory_order_seq_cst);
  bool signaled = has_data(std::memory_order_seq_cst);
  if (!signaled) {
    signaled = kernel_wait();
  }
  reader_sleeping->store(false, std::memory_order_release);
  return signaled;
}

// Called by the writer after it stores write_pointer. Returns false when the render thread will see the data without
// the event.
[[nodiscard]] inline bool ReaderNeedsSignal(const std::atomic<bool>& reader_sleeping) {
  std::atomic_thread_fence(std::memory_order_seq_cst);
  return reader_sleeping.load(std::memory_order_relaxed);
}

}  // namespace batmanac::engine_cpu
