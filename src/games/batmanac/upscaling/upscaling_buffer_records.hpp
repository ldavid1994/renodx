/*
 * Copyright (C) 2026 boostedwarr
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <d3d11.h>

#include <array>
#include <atomic>
#include <bit>
#include <bitset>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <span>
#include <unordered_map>
#include <utility>
#include <vector>

#include <gtl/phmap.hpp>

#include "../../../utils/data.hpp"
#include "./upscaling_types.hpp"

// Render thread copies of state that other threads change. Draws read the copies without a lock while the matching
// change counter stays the same.
namespace batmanac::upscaling {

// Change counters of a shared map, selected by a hash of the key. Two keys can share a counter, which only causes an
// extra read of the map.
// - A writer changes the map first and then counts the change.
// - A reader reads the counter first and then the map. A change in between leaves the older count with the copy, so the
//   next draw reads the map again.
template <std::size_t COUNT>
class ChangeCounters {
  static_assert(std::has_single_bit(COUNT));

 public:
  [[nodiscard]] std::uint32_t Read(std::uint64_t key) const { return counters[IndexOf(key)].load(std::memory_order_acquire); }
  void Count(std::uint64_t key) { counters[IndexOf(key)].fetch_add(1u, std::memory_order_release); }

 private:
  // Multiplicative hash, since the low bits of object addresses are equal.
  [[nodiscard]] static std::size_t IndexOf(std::uint64_t key) {
    return (static_cast<std::uint32_t>(key) * 0x9E3779B1u) >> (32 - std::countr_zero(COUNT));
  }
  std::array<std::atomic<std::uint32_t>, COUNT> counters = {};
};

// Count of a copy that was never read. Counters have 32 bits and never reach it.
inline constexpr std::uint64_t NEVER_READ = UINT64_MAX;

// Vertex and index buffers that the engine RHI locked for writing on any thread, by D3D buffer, until destroyed.
static renodx::utils::data::ParallelFlatHashMap<std::uintptr_t, EngineWrittenBuffer, std::shared_mutex> engine_written;
// Counted after each unlock, record creation and buffer destruction, even when a destroyed buffer had no record.
static ChangeCounters<1024> engine_written_changes;
// Last identifier assigned to a record of engine_written.
static std::atomic<std::uint64_t> engine_written_lifetimes = 0u;

// A buffer's engine_written record as last read, and the versions that player renders drew. Render thread only.
struct DrawnBuffer {
  std::uint64_t changes = NEVER_READ;
  // Copied from the record. The lifetime is 0 when the buffer has none.
  std::uint64_t lifetime = 0u;
  std::uint64_t version = 0u;
  std::uint64_t written_render = UINT64_MAX;
  std::uintptr_t writer = 0u;
  std::shared_ptr<const std::vector<std::byte>> bytes;
  std::shared_ptr<const MorphInputs> morph_inputs;
  // Whether the buffer is DYNAMIC and has no record (an RHI ring buffer).
  bool ring_buffer = false;
  // The version drawn by each of the last two player renders.
  std::array<DrawnVersion, 2> drawn = {};
  // Binds in each of the last two player renders through unknown input layouts, at a binding that may be read.
  std::array<UnknownLayoutBinds, 2> unknown_layout_binds = {};
};
// Entries stay in place when the map grows.
using DrawnBuffers = gtl::node_hash_map<std::uintptr_t, DrawnBuffer>;

// Returns a buffer's entry with the current values of its record, or null when it has no record. Reads the record only
// after a change. A record with another lifetime belongs to a new buffer at the same address, which was not drawn yet.
[[nodiscard]] static DrawnBuffer* FindDrawnBuffer(DrawnBuffers* drawn_buffers, std::uintptr_t buffer) {
  const std::uint32_t changes = engine_written_changes.Read(buffer);
  const auto found = drawn_buffers->find(buffer);
  DrawnBuffer* entry = (found == drawn_buffers->end() ? nullptr : &found->second);
  if (entry != nullptr && entry->changes == changes) return (entry->lifetime != 0u ? entry : nullptr);
  bool recorded = false;
  engine_written.if_contains(buffer, [&](const auto& record) {
    const auto& [key, written] = record;
    if (entry == nullptr) {
      entry = &(*drawn_buffers)[buffer];
    }
    if (entry->lifetime != written.lifetime) {
      *entry = {.lifetime = written.lifetime};
    }
    entry->changes = changes;
    entry->version = written.version;
    entry->written_render = written.written_render;
    entry->writer = written.writer;
    entry->bytes = written.bytes;
    entry->morph_inputs = written.morph_inputs;
    recorded = true;
  });
  if (recorded) return entry;
  if (entry != nullptr) {
    *entry = {.changes = changes};
  }
  return nullptr;
}

// Returns the entry of a buffer that a draw binds. A buffer that no lock has written yet (created with its contents)
// gets a record at version 0, so its first lock after the draw counts as a rewrite. Returns null for a DYNAMIC buffer
// that no lock wrote (an RHI ring buffer).
template <typename Buffer>
[[nodiscard]] static DrawnBuffer* RecordDrawnBuffer(DrawnBuffers* drawn_buffers, Buffer* buffer) {
  const auto key = reinterpret_cast<std::uintptr_t>(buffer);
  if (DrawnBuffer* const entry = FindDrawnBuffer(drawn_buffers, key); entry != nullptr) return entry;
  // A change of the buffer's record or its destruction resets the entry, so the flag belongs to this buffer.
  if (const auto found = drawn_buffers->find(key); found != drawn_buffers->end() && found->second.ring_buffer) return nullptr;
  D3D11_BUFFER_DESC desc = {};
  buffer->GetDesc(&desc);
  if (desc.Usage == D3D11_USAGE_DYNAMIC) {
    DrawnBuffer& entry = (*drawn_buffers)[key];
    // Read the record again into the entry, in case a lock created it after the read above.
    if (DrawnBuffer* const locked = FindDrawnBuffer(drawn_buffers, key); locked != nullptr) return locked;
    entry.ring_buffer = true;
    return nullptr;
  }
  engine_written.lazy_emplace_l(
      key, [](const auto&) {},
      [&](const auto& construct) { construct(key, EngineWrittenBuffer{.lifetime = ++engine_written_lifetimes}); });
  engine_written_changes.Count(key);
  return FindDrawnBuffer(drawn_buffers, key);
}

// Returns whether the engine wrote a buffer after the player render before frame drew it. That is the case when the
// version that render drew, or bound through an unknown input layout, is not the current one, or when it bound two
// versions. If that render did not draw the buffer, any unlock in this render counts.
[[nodiscard]] static bool WrittenSinceDrawn(const DrawnBuffer& buffer, std::uint64_t frame) {
  const UnknownLayoutBinds& unknown_layout = buffer.unknown_layout_binds[(frame - 1u) & 1u];
  const bool unknown_layout_rewritten = unknown_layout.frame + 1u == frame && (unknown_layout.mixed || unknown_layout.version != buffer.version);
  const DrawnVersion& previous = buffer.drawn[(frame - 1u) & 1u];
  if (previous.frame + 1u == frame) return unknown_layout_rewritten || previous.mixed || previous.version != buffer.version;
  return unknown_layout_rewritten || buffer.written_render == frame;
}

inline const DrawnVersion NOT_DRAWN = {};

// State of a buffer read by a draw of a replayed pass.
// - Whether the engine wrote it after the previous player render drew it, so the version drawn then is not the current
//   one. If that render did not draw it, any later unlock counts.
// - Its record identifier (0 for none), the version that render drew, and the return address of its last lock.
// - For a morph delta buffer, the inputs of the rebuild that wrote it.
// A DYNAMIC buffer that no lock wrote is one of the RHI's ring buffers, filled from CPU data at every draw.
struct StreamWrite {
  bool written = false;
  std::uint64_t lifetime = 0u;
  std::uint64_t version = 0u;
  // The version that the previous player render drew. Points into the buffer's DrawnBuffer during the draw.
  const DrawnVersion* previous_drawn = &NOT_DRAWN;
  std::uintptr_t writer = 0u;
  std::shared_ptr<const MorphInputs> morph_inputs;
};

// Notes that the player render draws a buffer's current version, and returns the buffer's write state. A draw through
// an unknown input layout may not read the buffer, so it notes only that this render bound it.
static void NoteDrawnBuffer(DrawnBuffer* buffer, std::uint64_t frame, bool known_layout, std::pair<std::uint32_t, std::uint32_t> binding, StreamWrite* stream_write) {
  const DrawnVersion& previous = buffer->drawn[(frame - 1u) & 1u];
  if (previous.frame + 1u == frame) {
    stream_write->previous_drawn = &previous;
  }
  stream_write->written = WrittenSinceDrawn(*buffer, frame);
  stream_write->lifetime = buffer->lifetime;
  stream_write->version = buffer->version;
  stream_write->writer = buffer->writer;
  stream_write->morph_inputs = buffer->morph_inputs;
  DrawnVersion& drawn = buffer->drawn[frame & 1u];
  // A draw that may read the buffer at any binding makes this render's bindings ambiguous.
  if (!known_layout) {
    UnknownLayoutBinds& unknown_layout = buffer->unknown_layout_binds[frame & 1u];
    if (unknown_layout.frame != frame) {
      unknown_layout = {.frame = frame, .version = buffer->version};
    } else if (unknown_layout.version != buffer->version) {
      unknown_layout.mixed = true;
    }
    drawn.several_bindings = drawn.several_bindings || drawn.frame == frame;
    return;
  }
  if (drawn.frame == frame && drawn.version != buffer->version) {
    drawn = {.frame = frame, .version = buffer->version, .mixed = true};
  } else if (drawn.frame != frame) {
    drawn = {.frame = frame,
             .version = buffer->version,
             .bytes = buffer->bytes,
             .morph_inputs = buffer->morph_inputs,
             .binding = binding,
             .several_bindings = buffer->unknown_layout_binds[frame & 1u].frame == frame};
  } else if (drawn.binding != binding) {
    drawn.several_bindings = true;
  }
}

// Elements of each game input layout, followed by copies for a velocity copy's last-frame inputs. The copies use the
// PREV_ prefix and input slots offset by PREVIOUS_VERTEX_BUFFER_SLOT. The names point into semantic_names.
static renodx::utils::data::ParallelFlatHashMap<std::uint64_t, std::vector<D3D11_INPUT_ELEMENT_DESC>, std::shared_mutex> input_layout_elements;
// Counted after each change of input_layout_elements.
static ChangeCounters<256> input_layout_changes;

// The vertex buffer slots that an input layout reads, as last looked up.
struct LayoutReads {
  std::uintptr_t input_layout = 0u;
  std::uint64_t changes = NEVER_READ;
  std::bitset<CAPTURED_VERTEX_BUFFER_SLOTS> read_slots;
  bool known_layout = false;
};
using LayoutLookups = std::array<LayoutReads, 64>;

// Returns the vertex buffer slots read by a game input layout's elements, or every slot for an unknown layout.
[[nodiscard]] static const LayoutReads& FindLayoutReads(LayoutLookups* lookups, std::uintptr_t input_layout) {
  const std::uint32_t changes = input_layout_changes.Read(input_layout);
  LayoutReads& reads = (*lookups)[((static_cast<std::uint32_t>(input_layout) * 0x9E3779B1u) >> 16u) % std::tuple_size_v<LayoutLookups>];
  if (reads.input_layout == input_layout && reads.changes == changes) return reads;
  reads = {.input_layout = input_layout, .changes = changes};
  input_layout_elements.if_contains(input_layout, [&](const auto& entry) {
    const auto& [layout, elements] = entry;
    reads.known_layout = true;
    // The first half holds the game elements.
    for (const D3D11_INPUT_ELEMENT_DESC& element : std::span(elements).first(elements.size() / 2u)) {
      if (element.InputSlot < reads.read_slots.size()) {
        reads.read_slots.set(element.InputSlot);
      }
    }
  });
  if (!reads.known_layout) {
    reads.read_slots.set();
  }
  return reads;
}

// Render thread lookups in a hash map that other threads only insert into. Its nodes stay in place, so a found value
// stays valid until the map is cleared. Clear the lookups together with the map.
template <typename Value>
class NodeLookups {
 public:
  // changes is incremented after each insert.
  [[nodiscard]] Value* Find(std::uint32_t key, std::unordered_map<std::uint32_t, Value>* map, std::shared_mutex* mutex, const std::atomic<std::uint32_t>& changes) {
    Entry& entry = entries[key % entries.size()];
    const std::uint32_t current_changes = changes.load(std::memory_order_acquire);
    if (entry.key == key && entry.changes == current_changes) return entry.value;
    const std::shared_lock lock(*mutex);
    const auto found = map->find(key);
    entry = {.key = key, .changes = current_changes, .value = (found == map->end() ? nullptr : &found->second)};
    return entry.value;
  }
  void Clear() { entries = {}; }

 private:
  struct Entry {
    std::uint32_t key = 0u;
    std::uint64_t changes = NEVER_READ;
    Value* value = nullptr;
  };
  std::array<Entry, 64> entries = {};
};

// Render thread lookups of the biased twins, each with a reference. A bind therefore needs no lock and no reference of
// its own.
template <typename Sampler>
class TwinLookups {
 public:
  // Call before the lookups of a bind. Releases the references after a change of the twins. Do not hold the twins'
  // mutex, because a last release runs the sampler destroy callback.
  void Refresh(const std::atomic<std::uint32_t>& changes) {
    const std::uint32_t current_changes = changes.load(std::memory_order_acquire);
    if (read_changes == current_changes) return;
    Release();
    read_changes = current_changes;
  }
  // Returns the twin of a game sampler, or null without one. The caller releases *displaced after the bind when it is
  // set, because an earlier lookup of the same bind can have returned it.
  [[nodiscard]] Sampler* Find(std::uint64_t game_sampler, const std::unordered_map<std::uint64_t, Sampler*>& twins, std::shared_mutex* mutex, Sampler** displaced) {
    Entry& entry = entries[((static_cast<std::uint32_t>(game_sampler) * 0x9E3779B1u) >> 16u) % entries.size()];
    if (entry.looked_up && entry.game_sampler == game_sampler) return entry.twin;
    *displaced = entry.twin;
    entry = {.game_sampler = game_sampler, .looked_up = true};
    const std::shared_lock lock(*mutex);
    if (const auto found = twins.find(game_sampler); found != twins.end()) {
      entry.twin = found->second;
      entry.twin->AddRef();
    }
    return entry.twin;
  }
  void Release() {
    for (Entry& entry : entries) {
      if (entry.twin != nullptr) {
        entry.twin->Release();
      }
      entry = {};
    }
    read_changes = NEVER_READ;
  }

 private:
  struct Entry {
    std::uint64_t game_sampler = 0u;
    Sampler* twin = nullptr;
    bool looked_up = false;
  };
  std::uint64_t read_changes = NEVER_READ;
  std::array<Entry, 64> entries = {};
};

// Held bound shader states whose vertex shader was destroyed on any thread. The render thread takes them before the
// next cache lookup.
class EndedStates {
 public:
  void Add(const std::vector<std::uintptr_t>& ended) {
    const std::unique_lock lock(mutex);
    states.insert(states.end(), ended.begin(), ended.end());
    pending.store(true, std::memory_order_release);
  }
  [[nodiscard]] std::vector<std::uintptr_t> Take() {
    if (!pending.load(std::memory_order_acquire)) return {};
    const std::unique_lock lock(mutex);
    pending.store(false, std::memory_order_relaxed);
    return std::exchange(states, {});
  }

 private:
  std::shared_mutex mutex;
  std::vector<std::uintptr_t> states;
  std::atomic<bool> pending = false;
};

}  // namespace batmanac::upscaling
