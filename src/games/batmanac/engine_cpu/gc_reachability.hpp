/*
 * Copyright (C) 2026 boostedwarr
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <immintrin.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <memory>
#include <thread>
#include <vector>

// Multithreaded reachability walk of the UE3 garbage collection. Clears the unreachable flag of every object reachable
// from the root objects and nulls references to pending-kill objects, matching the stock walk.
namespace batmanac::engine_cpu {

// Object flags, in the low dword.
constexpr std::uint32_t OBJECT_UNREACHABLE = 0x80000u;
constexpr std::uint32_t OBJECT_PENDING_KILL = 0x8000000u;
// Set on objects for which the base AddReferencedObjects adds an object from a global map.
constexpr std::uint32_t OBJECT_HAS_MAPPED_REFERENCE = 0x40000000u;
// UObject vtable slot of AddReferencedObjects.
constexpr std::size_t ADD_REFERENCED_OBJECTS_SLOT = 0x108u / 4u;

template <typename T>
struct EngineArray {
  T* data;
  std::int32_t count;
  std::int32_t capacity;
};

// A class's reference tokens:
// - Bits 0-7: how many enclosing arrays end after this token.
// - Bits 8-15: the ReferenceToken.
// - Bits 16-31: byte offset of the reference in its object or struct.
struct GcClass {
  std::array<std::byte, 0x19Cu> unused;
  EngineArray<const std::uint32_t> tokens;
};
static_assert(sizeof(void*) != 4u || offsetof(GcClass, tokens) == 0x19Cu);

struct GcObject {
  void* const* vtable;
  std::uint32_t index;
  std::uint32_t flags;
  std::array<std::uint32_t, 6u> unused;
  const GcClass* object_class;
};
static_assert(sizeof(void*) != 4u || offsetof(GcObject, flags) == 0x08u);
static_assert(sizeof(void*) != 4u || offsetof(GcObject, object_class) == 0x24u);

enum class ReferenceToken : std::uint8_t {
  OBJECT = 1u,
  // Keeps its reference to a pending-kill object.
  PERSISTENT_OBJECT = 2u,
  OBJECT_ARRAY = 3u,
  // Followed by the stride, and by the index of the first token after the array.
  STRUCT_ARRAY = 4u,
  // Followed by the stride and the element count.
  FIXED_ARRAY = 5u,
  END_OF_STREAM = 6u,
  // A reference with a function name after it.
  SCRIPT_DELEGATE = 7u,
};

// Engine data that the walk reads.
struct GcEngine {
  // References into this address range are skipped.
  std::uintptr_t permanent_objects_begin;
  std::uintptr_t permanent_objects_end;
  const void* base_add_referenced_objects;
};

class ReachabilityWalker {
 public:
  // Waves below this count run on the calling thread alone.
  static constexpr std::uint32_t PARALLEL_MIN_OBJECTS = 256u;

  explicit ReachabilityWalker(std::uint32_t worker_count) : participants_(worker_count + 1u) {
    workers_.reserve(worker_count);
    try {
      for (std::uint32_t worker = 0u; worker < worker_count; ++worker) {
        workers_.emplace_back([this, participant = &participants_[worker + 1u]] { RunWorker(participant); });
      }
    } catch (...) {
      StopWorkers();
      throw;
    }
  }
  ~ReachabilityWalker() { StopWorkers(); }
  ReachabilityWalker(const ReachabilityWalker&) = delete;
  ReachabilityWalker& operator=(const ReachabilityWalker&) = delete;

  // Allocates the lists for a collection over at most object_count objects. Throws std::bad_alloc.
  void Reserve(std::uint32_t object_count) {
    if (claimed_.size() >= object_count) return;
    wave_.reserve(object_count);
    deferred_.resize(object_count);
    claimed_.resize(object_count);
  }

  // Walks from the root objects until no new object is reachable. Call Reserve first. add_referenced_objects(object,
  // objects) runs on the calling thread. It calls the object's AddReferencedObjects and appends the added objects,
  // whose unreachable flags are already cleared.
  template <typename AddReferencedObjects>
  void Walk(const EngineArray<GcObject*>& roots, const GcEngine& engine, const AddReferencedObjects& add_referenced_objects) {
    engine_ = engine;
    wave_.assign(roots.data, roots.data + roots.count);
    while (!wave_.empty()) {
      if (workers_.empty() || wave_.size() < PARALLEL_MIN_OBJECTS) {
        WalkObjects(0u, wave_.size(), &participants_.front());
      } else {
        const auto chunk_count = static_cast<std::uint32_t>((wave_.size() + CHUNK_OBJECTS - 1u) / CHUNK_OBJECTS);
        unfinished_chunks_.store(chunk_count, std::memory_order_relaxed);
        unclaimed_chunks_.store(chunk_count, std::memory_order_release);
        WakeWorkers();
        WalkUnclaimedChunks(&participants_.front());
        for (std::int32_t poll = 0; unfinished_chunks_.load(std::memory_order_acquire) != 0u; ++poll) {
          if (poll < POLLS_PER_CLOCK_READ * POLLS_PER_CLOCK_READ) {
            _mm_pause();
          } else {
            // Yield, since the OS may have preempted a worker in the middle of a chunk.
            std::this_thread::yield();
          }
        }
      }
      const auto claimed_count = static_cast<std::ptrdiff_t>(claimed_count_.exchange(0u, std::memory_order_relaxed));
      const std::uint32_t deferred_count = deferred_count_.exchange(0u, std::memory_order_relaxed);
      wave_.assign(claimed_.begin(), claimed_.begin() + claimed_count);
      for (std::uint32_t index = 0u; index < deferred_count; ++index) {
        add_referenced_objects(deferred_[index], &wave_);
        // Walk the object's tokens in the next wave. Objects are aligned, so bit 0 is free for the mark.
        wave_.push_back(reinterpret_cast<GcObject*>(reinterpret_cast<std::uintptr_t>(deferred_[index]) | REFERENCES_ADDED));
      }
    }
  }

 private:
  static constexpr std::uint32_t CHUNK_OBJECTS = 128u;
  // Prefetch distance of objects and references.
  static constexpr std::size_t OBJECT_PREFETCH_DISTANCE = 8u;
  static constexpr std::uint32_t REFERENCE_PREFETCH_DISTANCE = 16u;
  static constexpr std::size_t MAX_ARRAY_DEPTH = 128u;
  // Marks a wave entry whose AddReferencedObjects has already run.
  static constexpr std::uintptr_t REFERENCES_ADDED = 1u;
  // Time a worker polls for the next wave before it sleeps.
  static constexpr std::chrono::microseconds WORKER_SPIN_TIME{100};
  static constexpr std::int32_t POLLS_PER_CLOCK_READ = 64;

  struct ArrayFrame {
    std::byte* data;
    std::uint32_t stride;
    std::int32_t remaining;
    std::uint32_t first_token;
  };
  struct PendingReference {
    GcObject** slot;
    ReferenceToken token;
  };
  // The scratch memory of one thread.
  struct alignas(64) Participant {
    std::array<ArrayFrame, MAX_ARRAY_DEPTH> frames;
    std::array<PendingReference, REFERENCE_PREFETCH_DISTANCE> pending;
    std::uint32_t pending_begin = 0u;
    std::uint32_t pending_end = 0u;
    std::array<GcObject*, 256u> claimed;
    std::uint32_t claimed_count = 0u;
  };

  static std::uint32_t ReadFlags(GcObject* object) { return std::atomic_ref(object->flags).load(std::memory_order_relaxed); }

  void FlushClaimed(Participant* participant) {
    const std::uint32_t begin = claimed_count_.fetch_add(participant->claimed_count, std::memory_order_relaxed);
    assert(begin + participant->claimed_count <= claimed_.size());
    std::copy_n(participant->claimed.begin(), participant->claimed_count, claimed_.begin() + static_cast<std::ptrdiff_t>(begin));
    participant->claimed_count = 0u;
  }

  // Reads the slot again, because an earlier token of the same object may have nulled it.
  void ResolveOldestReference(Participant* participant) {
    const auto [slot, token] = participant->pending[participant->pending_begin++ % REFERENCE_PREFETCH_DISTANCE];
    GcObject* object = *slot;
    if (object == nullptr) return;
    const std::uint32_t flags = ReadFlags(object);
    if (token != ReferenceToken::PERSISTENT_OBJECT && (flags & OBJECT_PENDING_KILL) != 0u) {
      *slot = nullptr;
      if (token == ReferenceToken::SCRIPT_DELEGATE) {
        auto* function_name = reinterpret_cast<std::uint32_t*>(slot + 1);
        function_name[0] = 0u;
        function_name[1] = 0u;
      }
      return;
    }
    if ((flags & OBJECT_UNREACHABLE) == 0u) return;
    // Several threads can find the same object. The one that clears the flag adds it to the next wave.
    if ((std::atomic_ref(object->flags).fetch_and(~OBJECT_UNREACHABLE, std::memory_order_relaxed) & OBJECT_UNREACHABLE) == 0u) return;
    participant->claimed[participant->claimed_count++] = object;
    if (participant->claimed_count == participant->claimed.size()) {
      FlushClaimed(participant);
    }
  }

  void AddReference(Participant* participant, GcObject** slot, ReferenceToken token) {
    GcObject* object = *slot;
    if (object == nullptr) return;
    const auto address = reinterpret_cast<std::uintptr_t>(object);
    if (address >= engine_.permanent_objects_begin && address < engine_.permanent_objects_end) return;
    _mm_prefetch(reinterpret_cast<const char*>(&object->flags), _MM_HINT_T0);
    if (participant->pending_end - participant->pending_begin == REFERENCE_PREFETCH_DISTANCE) {
      ResolveOldestReference(participant);
    }
    participant->pending[participant->pending_end++ % REFERENCE_PREFETCH_DISTANCE] = {.slot = slot, .token = token};
  }

  void WalkObjects(std::size_t begin, std::size_t end, Participant* participant) {
    for (std::size_t index = begin; index < end; ++index) {
      if (index + OBJECT_PREFETCH_DISTANCE < end) {
        const auto* ahead = reinterpret_cast<const char*>(wave_[index + OBJECT_PREFETCH_DISTANCE]);
        _mm_prefetch(ahead, _MM_HINT_T0);
        _mm_prefetch(ahead + 0x80, _MM_HINT_T0);
        _mm_prefetch(ahead + 0x100, _MM_HINT_T0);
        _mm_prefetch(ahead + 0x180, _MM_HINT_T0);
      }
      const auto entry = reinterpret_cast<std::uintptr_t>(wave_[index]);
      auto* object = reinterpret_cast<GcObject*>(entry & ~REFERENCES_ADDED);
      if ((entry & REFERENCES_ADDED) == 0u
          && (object->vtable[ADD_REFERENCED_OBJECTS_SLOT] != engine_.base_add_referenced_objects || (ReadFlags(object) & OBJECT_HAS_MAPPED_REFERENCE) != 0u)) {
        // AddReferencedObjects runs on the calling thread and before the object's tokens.
        const std::uint32_t slot = deferred_count_.fetch_add(1u, std::memory_order_relaxed);
        assert(slot < deferred_.size());
        deferred_[slot] = object;
        continue;
      }
      const EngineArray<const std::uint32_t>& stream = object->object_class->tokens;
      const std::uint32_t* tokens = stream.data;
      ArrayFrame* frame = participant->frames.data();
      // Return counts never close the object's frame.
      *frame = {.data = reinterpret_cast<std::byte*>(object), .stride = 0u, .remaining = -1, .first_token = 0u};
      std::byte* data = frame->data;
      std::uint32_t next_token = 0u;
      std::int32_t return_count = 0;
      bool walking = true;
      while (walking) {
        for (std::int32_t returned = 0; returned < return_count; ++returned) {
          --frame->remaining;
          if (frame->remaining > 0) {
            frame->data += frame->stride;
            data = frame->data;
            next_token = frame->first_token;
            break;
          }
          assert(frame != participant->frames.data());
          --frame;
          data = frame->data;
        }
        assert(next_token < static_cast<std::uint32_t>(stream.count));
        const std::uint32_t token = tokens[next_token++];
        const auto type = static_cast<ReferenceToken>((token >> 8u) & 0xFFu);
        std::byte* field = data + (token >> 16u);
        switch (type) {
          case ReferenceToken::OBJECT:
          case ReferenceToken::PERSISTENT_OBJECT:
          case ReferenceToken::SCRIPT_DELEGATE:
            return_count = static_cast<std::int32_t>(token & 0xFFu);
            AddReference(participant, reinterpret_cast<GcObject**>(field), type);
            break;
          case ReferenceToken::OBJECT_ARRAY: {
            return_count = static_cast<std::int32_t>(token & 0xFFu);
            const auto& objects = *reinterpret_cast<const EngineArray<GcObject*>*>(field);
            for (std::int32_t element = 0; element < objects.count; ++element) {
              AddReference(participant, objects.data + element, ReferenceToken::OBJECT);
            }
            break;
          }
          case ReferenceToken::STRUCT_ARRAY: {
            const auto& structs = *reinterpret_cast<const EngineArray<std::byte>*>(field);
            const std::uint32_t stride = tokens[next_token++];
            const std::uint32_t skip_info = tokens[next_token];
            const std::uint32_t skip_token = next_token + (skip_info >> 8u);
            ++next_token;
            ++frame;
            assert(frame < participant->frames.data() + participant->frames.size());
            *frame = {.data = structs.data, .stride = stride, .remaining = structs.count, .first_token = next_token};
            data = frame->data;
            if (structs.count == 0) {
              // The last token inside the array also closes the arrays around it. The skip token's low byte is how many
              // of its returns belong to arrays nested in this one.
              return_count = static_cast<std::int32_t>(tokens[skip_token - 1u] & 0xFFu) - static_cast<std::int32_t>(skip_info & 0xFFu);
              next_token = skip_token;
            } else {
              return_count = 0;
            }
            break;
          }
          case ReferenceToken::FIXED_ARRAY: {
            const std::uint32_t stride = tokens[next_token++];
            const auto count = static_cast<std::int32_t>(tokens[next_token++]);
            ++frame;
            assert(frame < participant->frames.data() + participant->frames.size());
            *frame = {.data = data, .stride = stride, .remaining = count, .first_token = next_token};
            return_count = 0;
            break;
          }
          case ReferenceToken::END_OF_STREAM:
            walking = false;
            break;
          // The engine skips unknown tokens and applies the previous return count again.
          default: break;
        }
      }
    }
    while (participant->pending_begin != participant->pending_end) {
      ResolveOldestReference(participant);
    }
    FlushClaimed(participant);
  }

  // unclaimed_chunks_ is published after all data that a chunk reads. A claim therefore sees that data even on a thread
  // that slept through earlier waves.
  void WalkUnclaimedChunks(Participant* participant) {
    std::uint32_t unclaimed = unclaimed_chunks_.load(std::memory_order_relaxed);
    while (unclaimed != 0u) {
      if (!unclaimed_chunks_.compare_exchange_weak(unclaimed, unclaimed - 1u, std::memory_order_acquire, std::memory_order_relaxed)) continue;
      const std::size_t begin = std::size_t{unclaimed - 1u} * CHUNK_OBJECTS;
      WalkObjects(begin, std::min<std::size_t>(begin + CHUNK_OBJECTS, wave_.size()), participant);
      unfinished_chunks_.fetch_sub(1u, std::memory_order_release);
      unclaimed = unclaimed_chunks_.load(std::memory_order_relaxed);
    }
  }

  void WakeWorkers() {
    published_waves_.fetch_add(1u, std::memory_order_seq_cst);
    if (sleeping_workers_.load(std::memory_order_seq_cst) != 0u) {
      published_waves_.notify_all();
    }
  }

  void RunWorker(Participant* participant) {
    while (true) {
      // Read before the polls, so that a wave published after them ends the wait.
      const std::uint32_t seen_waves = published_waves_.load(std::memory_order_seq_cst);
      if (stopping_.load(std::memory_order_relaxed)) return;
      const auto spin_end = std::chrono::steady_clock::now() + WORKER_SPIN_TIME;
      bool found_work = false;
      do {
        for (std::int32_t poll = 0; poll < POLLS_PER_CLOCK_READ && !found_work; ++poll) {
          found_work = unclaimed_chunks_.load(std::memory_order_relaxed) != 0u;
          _mm_pause();
        }
      } while (!found_work && std::chrono::steady_clock::now() < spin_end);
      if (found_work) {
        WalkUnclaimedChunks(participant);
        continue;
      }
      sleeping_workers_.fetch_add(1u, std::memory_order_seq_cst);
      published_waves_.wait(seen_waves, std::memory_order_seq_cst);
      sleeping_workers_.fetch_sub(1u, std::memory_order_relaxed);
    }
  }

  void StopWorkers() {
    stopping_.store(true, std::memory_order_relaxed);
    WakeWorkers();
    workers_.clear();
  }

  GcEngine engine_ = {};
  // Objects of the current wave.
  std::vector<GcObject*> wave_;
  // Objects that the current wave made reachable, and those with a pending AddReferencedObjects call.
  std::vector<GcObject*> claimed_;
  std::vector<GcObject*> deferred_;
  alignas(64) std::atomic<std::uint32_t> claimed_count_ = 0u;
  std::atomic<std::uint32_t> deferred_count_ = 0u;
  alignas(64) std::atomic<std::uint32_t> unclaimed_chunks_ = 0u;
  alignas(64) std::atomic<std::uint32_t> unfinished_chunks_ = 0u;
  alignas(64) std::atomic<std::uint32_t> published_waves_ = 0u;
  std::atomic<std::uint32_t> sleeping_workers_ = 0u;
  std::atomic<bool> stopping_ = false;
  // The calling thread's scratch memory comes first, then one per worker.
  std::vector<Participant> participants_;
  // Declare last, so the threads are joined before the data they use is destroyed.
  std::vector<std::jthread> workers_;
};

}  // namespace batmanac::engine_cpu
