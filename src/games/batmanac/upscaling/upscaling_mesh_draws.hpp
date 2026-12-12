/*
 * Copyright (C) 2026 boostedwarr
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <d3d11.h>
#include <Windows.h>
#include <intrin.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bitset>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <format>
#include <initializer_list>
#include <memory>
#include <mutex>
#include <optional>
#include <ranges>
#include <shared_mutex>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

#include <include/reshade.hpp>

#include "./engine_offsets.hpp"
#include "./upscaling_types.hpp"
#include "./upscaling_state.hpp"
#include "./host_link.hpp"
#include "./upscaling_lifetimes.hpp"
#include "./upscaling_ambient_occlusion.hpp"

namespace batmanac::upscaling {

// The engine's draw from CPU data in progress on this thread, whose draw reaches the add-on inside the call.
struct CpuDataDraw {
  const std::byte* indices = nullptr;
  std::uint32_t index_stride = 0u;
  std::uint32_t vertex_count = 0u;
  std::optional<std::uint64_t> indices_hash;
  const std::byte* vertices = nullptr;
  std::uint32_t vertex_stride = 0u;
};
static thread_local CpuDataDraw cpu_data_draw;
struct NextSceneInfo {
  std::uintptr_t scene_info = 0u;
  std::uintptr_t view = 0u;
  std::uintptr_t mesh = 0u;
};
static thread_local NextSceneInfo next_scene_info;

// The scene render in progress on this thread: which one, the engine frame number its renderer holds (+0xC8),
// RenderDPGEnd's depth priority group while it runs, and the open engine calls after the fog with the outermost one's kind.
struct RenderBracket {
  SceneRender render = SceneRender::NONE;
  std::uint32_t engine_frame = 0u;
  std::optional<std::uint32_t> scene_group;
  std::uint32_t after_fog_calls = 0u;
  AfterFogBracket after_fog_bracket = AfterFogBracket::DISTORTION;
};
static thread_local RenderBracket render_bracket;

// The morph targets and weights of the rebuild running on this thread, which its delta buffer's unlock takes.
static thread_local std::shared_ptr<const MorphInputs> rebuilding_morph_inputs;


// How a mesh emitter's Render draws, by the tests Render makes on its emitter data: its own loop with one mesh element per
// particle, one instanced draw of a pool's particles (+0x148 bit 0 with both instance buffer objects), one CPU-instanced
// draw (RenderInstanced 0xA5D2C0: +0x148 bit 0 clear with +0x144 non-null), or another renderer.
enum class MeshEmitterPath : std::uint8_t {
  NONE,
  PER_PARTICLE,
  INSTANCED,
  INSTANCED_CPU,
  OTHER,
};

// The mesh emitter whose Render runs on this thread: its emitter data, rebuilt every frame; its emitter template, which
// names the emitter across frames (0 when its data had no Init); how it draws; its instance's spawn serials per slot when
// the data was built (null without them); and for a pool's data (pool not 0), drawn instanced in the player render:
// this frame's instances as last frame showed them (null when the pool was not drawn last frame or has no update).
struct RenderingMeshEmitter {
  const void* data = nullptr;
  std::uintptr_t emitter_template = 0u;
  std::uintptr_t emitter_instance = 0u;
  MeshEmitterPath path = MeshEmitterPath::NONE;
  std::shared_ptr<const std::vector<std::uint64_t>> spawns;
  std::uintptr_t pool = 0u;
  std::shared_ptr<const PoolLastFrame> last_frame;
  std::shared_ptr<const CpuInstancedSnapshot> cpu_instances;
  // Staged CPU-memory buffer for RenderInstanced (0xA5D2C0)'s WRITE_DISCARD lock, copied write-only to the mapping on
  // unlock so we never read from write-combined memory; owned by unique_ptr so moving at unlock never allocates.
  const void* cpu_lock_handle = nullptr;
  std::byte* cpu_lock_mapping = nullptr;
  std::unique_ptr<std::byte[]> cpu_lock_records;
  std::size_t cpu_lock_bytes = 0u;
};
static thread_local RenderingMeshEmitter rendering_mesh_emitter;
// Sets the vertex buffer slots a game input layout's elements read, every slot for a layout not known; true when known.
[[nodiscard]] static bool ReadVertexSlotsOf(ID3D11InputLayout* input_layout, std::bitset<CAPTURED_VERTEX_BUFFER_SLOTS>* read_slots) {
  bool known_layout = false;
  input_layout_elements.if_contains(reinterpret_cast<std::uintptr_t>(input_layout), [&](const auto& entry) {
    const auto& [layout, elements] = entry;
    known_layout = true;
    // The first half holds the game's elements.
    for (const D3D11_INPUT_ELEMENT_DESC& element : std::span(elements).first(elements.size() / 2u)) {
      if (element.InputSlot < read_slots->size()) {
        read_slots->set(element.InputSlot);
      }
    }
  });
  if (!known_layout) {
    read_slots->set();
  }
  return known_layout;
}

// Frees a view state's add-on view buffers of both frame parities.
static void ReleaseViewStateViews(std::array<FamilyView, 2>* views) {
  for (FamilyView& view : *views) {
    for (ID3D11Buffer* buffer : std::initializer_list<ID3D11Buffer*>{view.view, view.stage_views[0], view.stage_views[1]}) {
      if (buffer != nullptr) {
        buffer->Release();
      }
    }
  }
}

// The mesh LocalToWorld a vertex factory's SetMesh set up for the next DrawMesh on this thread, as the engine holds it
// and as uploaded (translated by the view's PreViewTranslation), with the mesh element it was set up for (0: none).
struct NextMeshTransform {
  std::array<float, 16> local_to_world = {};
  std::array<float, 16> uploaded = {};
  std::uintptr_t mesh = 0u;
  // The local vertex factory's shader parameters when its SetMesh set the element up (null for the other factories).
  const void* local_parameters = nullptr;
  // Whether a mesh emitter's per-particle loop set the element up, and the particle it set it up for: its emitter template
  // (0 when the emitter data kept no spawn serials), its slot and the serial of the slot's last PreSpawn when the data was
  // built.
  bool mesh_particle = false;
  std::uintptr_t particle_emitter_template = 0u;
  std::uint32_t particle_slot = 0u;
  std::uint64_t particle_spawn = 0u;
};
static thread_local NextMeshTransform next_mesh_transform;

// The skinned vertex factory (GPU-skin or APEX skin) the engine set up for the next DrawMesh on this thread, with the
// mesh element it was set up for (0: none).
struct NextSkinnedDraw {
  std::uintptr_t factory = 0u;
  // Where its shader parameter put the uploaded LocalToWorld: vertex shader slot, byte offset and size.
  UINT transform_slot = 0u;
  std::size_t transform_offset = 0u;
  std::size_t transform_bytes = 0u;
  std::uintptr_t mesh = 0u;
};
static thread_local NextSkinnedDraw next_skinned_draw;

// BatmanAC.exe's FGPUSkinVertexFactoryShaderParameters SetMesh(shader, mesh, view), which uploads the mesh's LocalToWorld
// translated by the view's PreViewTranslation; the mesh's vertex factory (+0x84) is the one whose palette the draw reads.
// __thiscall with three stack arguments: the function ends in ret 0Ch.
using SetSkinMeshFunction = void(__thiscall*)(void*, void*, void*, void*);
static SetSkinMeshFunction set_skin_mesh_trampoline = nullptr;

// Notes the LocalToWorld a vertex factory's SetMesh uploads for the next draw: the mesh element's (+0), translated by the
// view's PreViewTranslation (+0x240).
static void NoteMeshTransform(const void* mesh, const void* view) {
  std::memcpy(next_mesh_transform.local_to_world.data(), mesh, sizeof(next_mesh_transform.local_to_world));
  const auto view_translation = EngineField<std::array<float, 3>>(view, VIEW_PRE_VIEW_TRANSLATION_FIELD);
  next_mesh_transform.uploaded = next_mesh_transform.local_to_world;
  for (std::size_t axis = 0u; axis < 3u; ++axis) {
    next_mesh_transform.uploaded[12u + axis] = next_mesh_transform.local_to_world[12u + axis] + view_translation[axis];
  }
  next_mesh_transform.mesh = reinterpret_cast<std::uintptr_t>(mesh);
  next_mesh_transform.local_parameters = nullptr;
  next_mesh_transform.mesh_particle = rendering_mesh_emitter.path == MeshEmitterPath::PER_PARTICLE;
  next_mesh_transform.particle_emitter_template = 0u;
  if (!next_mesh_transform.mesh_particle || rendering_mesh_emitter.spawns == nullptr) return;
  // The loop builds each particle's element at +0x504 of its frame and keeps the particle at +0x38: the data's copy of
  // its instance's particles plus slot times stride, the slot PreSpawn gave the particle.
  const auto* particle = EngineField<const std::byte*>(static_cast<const std::byte*>(mesh) - MESH_PARTICLE_FRAME_ELEMENT_OFFSET, MESH_PARTICLE_FRAME_PARTICLE_FIELD);
  const auto* particles = EngineField<const std::byte*>(rendering_mesh_emitter.data, MESH_DATA_PARTICLES_FIELD);
  const auto stride = EngineField<std::int32_t>(rendering_mesh_emitter.data, MESH_DATA_PARTICLE_STRIDE_FIELD);
  const auto slot = static_cast<std::uint32_t>((particle - particles) / stride);
  const std::vector<std::uint64_t>& spawns = *rendering_mesh_emitter.spawns;
  next_mesh_transform.particle_emitter_template = rendering_mesh_emitter.emitter_template;
  next_mesh_transform.particle_slot = slot;
  next_mesh_transform.particle_spawn = (slot < spawns.size() ? spawns[slot] : 0u);
#ifndef NDEBUG
  const std::span active_slots(EngineField<const std::uint16_t*>(rendering_mesh_emitter.data, MESH_DATA_ACTIVE_SLOTS_FIELD),
                               static_cast<std::size_t>(std::max(EngineField<std::int32_t>(rendering_mesh_emitter.data, MESH_DATA_ACTIVE_COUNT_FIELD), 0)));
  assert((particle - particles) % stride == 0 && std::ranges::find(active_slots, next_mesh_transform.particle_slot) != active_slots.end()
         && "the mesh element is not a live particle's of the emitter's loop");
#endif
}

// Notes the skinned draw a SetMesh set up: the mesh's vertex factory (+0x84), and where the parameters (+4: buffer, byte
// offset and size) put the LocalToWorld translated by the view's PreViewTranslation.
static void NoteSkinnedDraw(const void* parameters, const void* mesh) {
  next_skinned_draw.factory = EngineField<std::uintptr_t>(mesh, MESH_ELEMENT_VERTEX_FACTORY_FIELD);
  // The LocalToWorld parameter (+4): buffer, byte offset and size, of which the engine writes at most 64 bytes.
  next_skinned_draw.transform_slot = EngineField<std::uint16_t>(parameters, SKIN_LOCAL_TO_WORLD_PARAMETER_FIELD + SHADER_PARAMETER_BUFFER_INDEX_FIELD);
  next_skinned_draw.transform_offset = EngineField<std::uint16_t>(parameters, SKIN_LOCAL_TO_WORLD_PARAMETER_FIELD + SHADER_PARAMETER_BYTE_OFFSET_FIELD);
  next_skinned_draw.transform_bytes = std::min<std::size_t>(EngineField<std::uint16_t>(parameters, SKIN_LOCAL_TO_WORLD_PARAMETER_FIELD + SHADER_PARAMETER_BYTE_COUNT_FIELD), sizeof(float) * 16u);
  next_skinned_draw.mesh = reinterpret_cast<std::uintptr_t>(mesh);
}

// A vertex factory's GetType (vtable +0x20): mov eax, the factory's FVertexFactoryType; ret.
using GetVertexFactoryTypeFunction = const void*(__thiscall*)(const void*);

// A vertex factory's type, as an image offset, by the engine's GetType.
static std::uintptr_t VertexFactoryType(const void* vertex_factory) {
  const auto get_vertex_factory_type = EngineField<GetVertexFactoryTypeFunction>(EngineField<const void*>(vertex_factory, VTABLE_FIELD), VERTEX_FACTORY_GET_TYPE_SLOT);
  return reinterpret_cast<std::uintptr_t>(get_vertex_factory_type(vertex_factory)) - game_image;
}

// BatmanAC.exe's local vertex factory shader parameters' SetMesh(shader, mesh, view), which static meshes and the APEX
// skin factories' draws use: the same LocalToWorld upload as the GPU-skin one, into VS b7 rows 0-3, then the sign of the
// determinant of the LocalToWorld's rotation (1 or -1; parameter +0xA, only when bound) and the mesh element's
// WorldToLocal (+0x40, the D3DX inverse of the LocalToWorld the element was built from; parameter +0x10).
// __thiscall with three stack arguments: ret 0Ch.
static SetSkinMeshFunction set_local_mesh_trampoline = nullptr;
// The engine's import of D3DXMatrixInverse(out, determinant, matrix), through which it builds mesh elements' WorldToLocal.
using MatrixInverseFunction = float*(__stdcall*)(float*, float*, const float*);
static MatrixInverseFunction matrix_inverse = nullptr;

static void __fastcall OnSetLocalMesh(void* parameters, void*, void* shader, void* mesh, void* view) {
  set_local_mesh_trampoline(parameters, shader, mesh, view);
  NoteMeshTransform(mesh, view);
  next_mesh_transform.local_parameters = parameters;
  if (std::ranges::find(APEX_SKIN_VERTEX_FACTORY_TYPE_OFFSETS, VertexFactoryType(EngineField<const void*>(mesh, MESH_ELEMENT_VERTEX_FACTORY_FIELD))) != APEX_SKIN_VERTEX_FACTORY_TYPE_OFFSETS.end()) {
    NoteSkinnedDraw(parameters, mesh);
  }
}

// The D3D11 RHI's LockVertexBuffer(handle, offset, size, read only), ret 10h, LockIndexBuffer(handle, offset, size), ret
// 0Ch, and their unlocks(handle), ret 4. A DYNAMIC buffer is mapped with WRITE_DISCARD; a DEFAULT one gets a heap block
// that the unlock uploads and frees; a read-only vertex lock reads through a staging copy. Every CPU write into an engine
// buffer passes through them; the handle is the D3D buffer + 4.
using LockVertexBufferFunction = void*(__thiscall*)(void*, void*, std::uint32_t, std::uint32_t, std::uint32_t);
using LockIndexBufferFunction = void*(__thiscall*)(void*, void*, std::uint32_t, std::uint32_t);
using UnlockBufferFunction = void(__thiscall*)(void*, void*);
static LockVertexBufferFunction lock_vertex_buffer_trampoline = nullptr;
static LockIndexBufferFunction lock_index_buffer_trampoline = nullptr;
static UnlockBufferFunction unlock_vertex_buffer_trampoline = nullptr;
static UnlockBufferFunction unlock_index_buffer_trampoline = nullptr;

// A read-only vertex lock of a DEFAULT buffer reads through a staging copy; a DYNAMIC one is mapped WRITE_DISCARD all the
// same.
static void NoteEngineLock(const void* handle, std::uint32_t offset, std::uint32_t size, const void* locked, bool read_only, std::uintptr_t writer,
                           std::uint32_t* byte_width_out = nullptr) {
  const std::uintptr_t key = EngineBufferKey(handle);
  if (key == 0u || locked == nullptr) return;
  D3D11_BUFFER_DESC desc = {};
  reinterpret_cast<ID3D11Buffer*>(key)->GetDesc(&desc);
  if (read_only && desc.Usage != D3D11_USAGE_DYNAMIC) return;
  if (byte_width_out != nullptr) {
    *byte_width_out = desc.ByteWidth;
  }
  auto open = [&](EngineWrittenBuffer* written) {
    written->locked_writer = writer;
    written->dynamic = desc.Usage == D3D11_USAGE_DYNAMIC;
    written->locked = static_cast<const std::byte*>(locked);
    written->locked_offset = offset;
    written->locked_size = size;
    written->byte_width = desc.ByteWidth;
  };
  engine_written.lazy_emplace_l(
      key, [&](auto& entry) {
        auto& [buffer, written] = entry;
        open(&written);
      },
      [&](const auto& construct) {
        EngineWrittenBuffer created = {.lifetime = ++engine_written_lifetimes};
        open(&created);
        construct(key, std::move(created));
      });
}

// Before the original frees a DEFAULT buffer's block: a vertex buffer written before keeps the new version's bytes
// (an index buffer and a buffer's first write keep none), and the version and its player render are raised.
static void NoteEngineUnlock(const void* handle, bool vertex_buffer) {
  const std::uintptr_t key = EngineBufferKey(handle);
  if (key == 0u) return;
  struct {
    const std::byte* locked = nullptr;
    std::uint32_t locked_offset = 0u;
    std::uint32_t locked_size = 0u;
    std::uint32_t byte_width = 0u;
    std::uintptr_t locked_writer = 0u;
    bool dynamic = false;
    std::uint64_t version = 0u;
    std::shared_ptr<const std::vector<std::byte>> bytes;
  } open;
  bool found = false;
  engine_written.modify_if(key, [&](auto& entry) {
    auto& [buffer, written] = entry;
    open.locked = written.locked;
    open.locked_offset = written.locked_offset;
    open.locked_size = written.locked_size;
    open.byte_width = written.byte_width;
    open.locked_writer = written.locked_writer;
    open.dynamic = written.dynamic;
    open.version = written.version;
    // Only a partial write of a vertex buffer builds on the current version's bytes.
    if (vertex_buffer && written.locked != nullptr && (written.locked_offset != 0u || written.locked_size != written.byte_width)) {
      open.bytes = written.bytes;
    }
    written.locked = nullptr;
    found = true;
  });
  // A read-only lock or one opened before the hooks has no block to read.
  if (!found || open.locked == nullptr) return;
  std::shared_ptr<const std::vector<std::byte>> bytes;
  const bool covered = open.locked_offset <= open.byte_width && open.locked_size <= open.byte_width - open.locked_offset;
  if (vertex_buffer && !open.dynamic && open.version != 0u && covered) {
    if (open.locked_offset == 0u && open.locked_size == open.byte_width) {
      bytes = std::make_shared<const std::vector<std::byte>>(open.locked, open.locked + open.locked_size);
    } else if (open.bytes != nullptr) {
      auto image = std::make_shared<std::vector<std::byte>>(*open.bytes);
      std::copy(open.locked, open.locked + open.locked_size, image->begin() + open.locked_offset);
      bytes = std::move(image);
    }
  }
  const std::shared_lock render_lock(shared_player_render.mutex);
  engine_written.modify_if(key, [&](auto& entry) {
    auto& [buffer, written] = entry;
    ++written.version;
    written.written_render = shared_player_render.value;
    written.writer = open.locked_writer;
    written.bytes = std::move(bytes);
    written.morph_inputs = (vertex_buffer ? rebuilding_morph_inputs : nullptr);
  });
}

// The record identifier of a buffer the draw binds. A buffer no lock wrote yet (created with its contents) gets a
// record at version 0, so that a first lock after the draw shows as a rewrite; 0 for a DYNAMIC one no lock wrote (an
// RHI ring buffer).
[[nodiscard]] static std::uint64_t RecordDrawnBuffer(ID3D11Buffer* buffer) {
  const auto key = reinterpret_cast<std::uintptr_t>(buffer);
  std::uint64_t lifetime = 0u;
  auto read_lifetime = [&](const auto& entry) {
    const auto& [buffer_key, record] = entry;
    lifetime = record.lifetime;
  };
  if (engine_written.if_contains(key, read_lifetime)) return lifetime;
  D3D11_BUFFER_DESC desc = {};
  buffer->GetDesc(&desc);
  if (desc.Usage == D3D11_USAGE_DYNAMIC) return 0u;
  engine_written.lazy_emplace_l(
      key, read_lifetime,
      [&](const auto& construct) {
        lifetime = ++engine_written_lifetimes;
        construct(key, EngineWrittenBuffer{.lifetime = lifetime});
      });
  return lifetime;
}

static void* __fastcall OnLockVertexBuffer(void* rhi, void*, void* handle, std::uint32_t offset, std::uint32_t size, std::uint32_t read_only) {
  const auto writer = reinterpret_cast<std::uintptr_t>(_ReturnAddress());
  void* const locked = lock_vertex_buffer_trampoline(rhi, handle, offset, size, read_only);
  void* returned = locked;
  RunAtBoundary("out of memory in the engine buffer lock hooks", [&]() {
    std::uint32_t byte_width = 0u;
    NoteEngineLock(handle, offset, size, locked, read_only != 0u, writer, &byte_width);
    // RenderInstanced (0xA5D2C0) fills its WRITE_DISCARD instance buffer sequentially and unlocks it right before
    // PDI->DrawMesh. Hand it cached CPU memory so we copy write-only to the mapping at unlock without reading WC memory.
    if (aa_resolving.load() && locked != nullptr && read_only == 0u && offset == 0u
        && rendering_mesh_emitter.path == MeshEmitterPath::INSTANCED_CPU && render_bracket.render == SceneRender::PLAYER
        && rendering_mesh_emitter.data != nullptr) {
      const auto* const instance_buffer = EngineField<const void*>(rendering_mesh_emitter.data, MESH_DATA_INSTANCE_BUFFER_FIELD);
      if (instance_buffer != nullptr && EngineField<const void*>(instance_buffer, INSTANCE_BUFFER_RHI_BUFFER_FIELD) == handle) {
        rendering_mesh_emitter.cpu_instances = nullptr;
        rendering_mesh_emitter.cpu_lock_handle = nullptr;
        rendering_mesh_emitter.cpu_lock_mapping = nullptr;
        rendering_mesh_emitter.cpu_lock_records.reset();
        rendering_mesh_emitter.cpu_lock_bytes = 0u;
        const auto count_raw = EngineField<std::int32_t>(rendering_mesh_emitter.data, MESH_DATA_ACTIVE_COUNT_FIELD);
        const auto slots_num = EngineField<std::int32_t>(rendering_mesh_emitter.data, MESH_DATA_ACTIVE_SLOTS_COUNT_FIELD);
        const auto* const active_slots = EngineField<const std::uint16_t*>(rendering_mesh_emitter.data, MESH_DATA_ACTIVE_SLOTS_FIELD);
        constexpr std::size_t MAX_CPU_INSTANCES = std::size_t{D3D11_REQ_RESOURCE_SIZE_IN_MEGABYTES_EXPRESSION_A_TERM} * 1024u * 1024u / POOL_INSTANCE_BYTES;
        if (rendering_mesh_emitter.spawns != nullptr && count_raw > 0 && count_raw <= slots_num && active_slots != nullptr) {
          const auto count = static_cast<std::size_t>(count_raw);
          if (count <= MAX_CPU_INSTANCES && size == count * POOL_INSTANCE_BYTES && size <= byte_width) {
            auto staged = std::make_unique_for_overwrite<std::byte[]>(size);
            rendering_mesh_emitter.cpu_lock_records = std::move(staged);
            rendering_mesh_emitter.cpu_lock_bytes = size;
            rendering_mesh_emitter.cpu_lock_handle = handle;
            rendering_mesh_emitter.cpu_lock_mapping = static_cast<std::byte*>(locked);
            returned = rendering_mesh_emitter.cpu_lock_records.get();
          }
        }
      }
    }
  });
  return returned;
}

static void* __fastcall OnLockIndexBuffer(void* rhi, void*, void* handle, std::uint32_t offset, std::uint32_t size) {
  const auto writer = reinterpret_cast<std::uintptr_t>(_ReturnAddress());
  void* const locked = lock_index_buffer_trampoline(rhi, handle, offset, size);
  RunAtBoundary("out of memory in the engine buffer lock hooks", [&]() { NoteEngineLock(handle, offset, size, locked, false, writer); });
  return locked;
}

static void __fastcall OnUnlockVertexBuffer(void* rhi, void*, void* handle) {
  RunAtBoundary("out of memory in the engine buffer lock hooks", [&]() {
    if (rendering_mesh_emitter.cpu_lock_handle != nullptr && rendering_mesh_emitter.cpu_lock_handle == handle) {
      std::byte* const mapping = rendering_mesh_emitter.cpu_lock_mapping;
      std::unique_ptr<std::byte[]> records = std::move(rendering_mesh_emitter.cpu_lock_records);
      const std::size_t record_bytes = rendering_mesh_emitter.cpu_lock_bytes;
      rendering_mesh_emitter.cpu_lock_handle = nullptr;
      rendering_mesh_emitter.cpu_lock_mapping = nullptr;
      rendering_mesh_emitter.cpu_lock_bytes = 0u;
      if (mapping != nullptr && records != nullptr && record_bytes != 0u) {
        std::memcpy(mapping, records.get(), record_bytes);
        if (rendering_mesh_emitter.data != nullptr && rendering_mesh_emitter.spawns != nullptr) {
          const auto count_raw = EngineField<std::int32_t>(rendering_mesh_emitter.data, MESH_DATA_ACTIVE_COUNT_FIELD);
          const auto slots_num = EngineField<std::int32_t>(rendering_mesh_emitter.data, MESH_DATA_ACTIVE_SLOTS_COUNT_FIELD);
          const auto* const active_slots = EngineField<const std::uint16_t*>(rendering_mesh_emitter.data, MESH_DATA_ACTIVE_SLOTS_FIELD);
          if (count_raw > 0 && count_raw <= slots_num && active_slots != nullptr && static_cast<std::size_t>(count_raw) == record_bytes / POOL_INSTANCE_BYTES) {
            const auto count = static_cast<std::size_t>(count_raw);
            auto keys = std::make_unique_for_overwrite<std::pair<std::uint16_t, std::uint64_t>[]>(count);
            const std::vector<std::uint64_t>& spawns = *rendering_mesh_emitter.spawns;
            for (std::size_t instance = 0u; instance < count; ++instance) {
              const std::uint16_t slot = active_slots[instance];
              keys[instance] = {slot, (slot < spawns.size() ? spawns[slot] : 0u)};
            }
            auto snapshot = std::make_shared<CpuInstancedSnapshot>();
            snapshot->records = std::move(records);
            snapshot->record_bytes = record_bytes;
            snapshot->keys = std::move(keys);
            snapshot->count = count;
            rendering_mesh_emitter.cpu_instances = std::move(snapshot);
          }
        }
      }
    }
    NoteEngineUnlock(handle, true);
  });
  unlock_vertex_buffer_trampoline(rhi, handle);
}

static void __fastcall OnUnlockIndexBuffer(void* rhi, void*, void* handle) {
  RunAtBoundary("out of memory in the engine buffer lock hooks", [&]() { NoteEngineUnlock(handle, false); });
  unlock_index_buffer_trampoline(rhi, handle);
}

// BatmanAC.exe's StartRenderingThread (no arguments, plain ret), game thread: sets the threaded-rendering flag and starts
// a new rendering thread. Between a stop and this start the engine writes the foliage proxies without their command.
using StartRenderingThreadFunction = void (*)();
static StartRenderingThreadFunction start_rendering_thread_trampoline = nullptr;

static void OnStartRenderingThread() {
  rendering_thread_starts.fetch_add(1u);
  start_rendering_thread_trampoline();
}

// Rendering threaded at the draw and through last player render and this one: the writers that skip their render command
// when rendering is not threaded ran in neither interval.
[[nodiscard]] static bool RenderingThreadedThroughLastRender(std::uint64_t frame) {
  const CountAtPlayerRender& current_starts = resolve_state.rendering_thread_starts[frame & 1u];
  const CountAtPlayerRender& last_starts = resolve_state.rendering_thread_starts[(frame & 1u) ^ 1u];
  return EngineField<std::uint32_t>(reinterpret_cast<const void*>(game_image), THREADED_RENDERING_OFFSET) != 0u && current_starts.frame == frame && last_starts.frame + 1u == frame
         && current_starts.count == last_starts.count;
}

// BatmanAC.exe's FSceneRenderer::Render, on the render thread: it draws a renderer's scene, the viewport's (queued by
// BeginRenderingViewFamily, which deletes it after) and the scene captures' alike. __thiscall without stack arguments:
// the function ends in a plain ret.
using RenderSceneFunction = void(__thiscall*)(void*);
static RenderSceneFunction render_scene_trampoline = nullptr;
static std::array<std::atomic<bool>, 2> unplaced_renders_logged = {};

// BatmanAC.exe's TickRenderingTickables, cdecl without arguments. Each engine tick starts on the render thread with the
// ResetDeferredUpdatesAndTickTickables command FEngineLoop::Tick queues before anything else of the tick, which calls it;
// without a rendering thread the tick calls it inline. The rendering thread's loop also calls it while it
// waits for the game thread: those calls start no tick.
#ifndef NDEBUG
using TickRenderingTickablesFunction = void(__cdecl*)();
static TickRenderingTickablesFunction tick_rendering_tickables_trampoline = nullptr;
static std::atomic<bool> other_tick_call_logged = false;
#endif

// The DrawMesh call in progress on this thread: the mesh element it draws (0: none), its drawing policy's material and
// vertex factory type, and its pass, from its caller (none for a caller not in DRAW_MESH_CALLERS). Every D3D draw inside it is that element's.
struct MeshBracket {
  std::uintptr_t mesh = 0u;
  std::uintptr_t material = 0u;
  // Its drawing policy's vertex factory type, as an image offset.
  std::uintptr_t vertex_factory_type = 0u;
  std::optional<MeshPass> pass;
  // The back-face index its policy's SetMeshRenderState handed FMeshDrawingPolicy::SetMeshRenderState for the element.
  std::optional<std::uint32_t> back_face;
  // A static draw list's element draw called DrawMesh: the element is an FStaticMesh.
  bool static_element = false;
};
static thread_local MeshBracket mesh_bracket;

// BatmanAC.exe's FMeshDrawingPolicy::DrawMesh(mesh element), shared by every drawing policy: it issues the one RHI draw
// of the element in its pass. __thiscall with one stack argument: the function ends in ret 4.
using DrawMeshFunction = void(__thiscall*)(void*, void*);
static DrawMeshFunction draw_mesh_trampoline = nullptr;
static std::atomic<bool> other_draw_mesh_call_logged = false;

// Whether a setup was noted for the mesh element of the DrawMesh in progress on this thread.
static bool SetUpForDrawnMesh(std::uintptr_t setup_mesh) {
  return setup_mesh != 0u && setup_mesh == mesh_bracket.mesh;
}

// Whether the DrawMesh in progress on this thread is in a pass whose draws get a history or a replay: base, base with
// fog density (translucency) or depth only. The other passes, shadow depth and dynamic light among them, keep the
// game's draw.
static bool InReplayedPass() {
  return mesh_bracket.pass == MeshPass::BASE || mesh_bracket.pass == MeshPass::BASE_FOG_DENSITY || mesh_bracket.pass == MeshPass::DEPTH_ONLY;
}

// BatmanAC.exe's FMeshDrawingPolicy::SetMeshRenderState, which every drawing policy's SetMeshRenderState in the base,
// translucency and depth-only passes calls once with its policy, mesh element and back-face index before the
// element's DrawMesh.
static MeshRenderStateFunction mesh_render_state_trampoline = nullptr;

// The policy, mesh element and back-face index of the FMeshDrawingPolicy::SetMeshRenderState entered last on this thread.
struct NextMeshRenderState {
  std::uintptr_t policy = 0u;
  std::uintptr_t mesh = 0u;
  std::uint32_t back_face = 0u;
};
static thread_local NextMeshRenderState next_mesh_render_state;

static std::uintptr_t __fastcall OnMeshRenderStateHelper(void* policy, void*, void* view, void* scene_info, void* mesh, std::uint32_t back_face, void* entry) {
  next_mesh_render_state = {.policy = reinterpret_cast<std::uintptr_t>(policy), .mesh = reinterpret_cast<std::uintptr_t>(mesh), .back_face = back_face};
  return mesh_render_state_trampoline(policy, view, scene_info, mesh, back_face, entry);
}

static void __fastcall OnDrawMesh(void* policy, void*, void* mesh) {
  const std::uintptr_t return_offset = reinterpret_cast<std::uintptr_t>(_ReturnAddress()) - game_image;
  const auto caller = std::ranges::lower_bound(DRAW_MESH_CALLERS, return_offset, {}, &DrawMeshCaller::return_offset);
  const bool known_caller = caller != DRAW_MESH_CALLERS.end() && caller->return_offset == return_offset;
  const MeshBracket outer_bracket = mesh_bracket;
  mesh_bracket = {.mesh = reinterpret_cast<std::uintptr_t>(mesh),
                  .material = EngineField<std::uintptr_t>(policy, POLICY_MATERIAL_FIELD),
                  .vertex_factory_type = VertexFactoryType(EngineField<const void*>(policy, POLICY_VERTEX_FACTORY_FIELD))};
  if (known_caller) {
    mesh_bracket.pass = caller->pass;
    mesh_bracket.static_element = !caller->direct;
    if (next_mesh_render_state.policy == reinterpret_cast<std::uintptr_t>(policy) && next_mesh_render_state.mesh == mesh_bracket.mesh) {
      mesh_bracket.back_face = next_mesh_render_state.back_face;
    }
  } else if (!other_draw_mesh_call_logged.exchange(true)) {
    RunAtBoundary("out of memory in the DrawMesh hook", [&]() {
      reshade::log::message(reshade::log::level::warning,
                            std::format("batmanac upscaling: DrawMesh called from 0x{:08X}, a caller not read; its draws get no motion", game_image + return_offset).c_str());
    });
  }
  // A setup noted for another element is not this draw's; a caller not read leaves the draw without any.
  std::array<std::uintptr_t*, 3> setup_meshes = {&next_scene_info.mesh, &next_mesh_transform.mesh, &next_skinned_draw.mesh};
  for (std::size_t kind = 0u; kind < setup_meshes.size(); ++kind) {
    std::uintptr_t& setup_mesh = *setup_meshes[kind];
    if (setup_mesh == 0u || (known_caller && setup_mesh == mesh_bracket.mesh)) continue;
#ifndef NDEBUG
    if (render_bracket.render != SceneRender::NONE && setup_mesh != mesh_bracket.mesh) {
      ++resolve_state.draw_bracket.dropped_setups[kind];
    }
#endif
    setup_mesh = 0u;
  }
#ifndef NDEBUG
  if (render_bracket.render != SceneRender::NONE) {
    ResolveState::DrawBracketTally& tally = resolve_state.draw_bracket;
    if (known_caller) {
      ++tally.brackets[static_cast<std::size_t>(caller->pass)];
      tally.without_material += (SetUpForDrawnMesh(next_scene_info.mesh) ? 0u : 1u);
    } else {
      ++tally.unknown_callers;
    }
  }
#endif
  draw_mesh_trampoline(policy, mesh);
  // Each setup serves one DrawMesh: a later element at the same address starts without one.
  next_scene_info = {};
  next_mesh_transform = {};
  next_skinned_draw = {};
  next_mesh_render_state = {};
  mesh_bracket = outer_bracket;
}

// BatmanAC.exe's render-thread body of the engine's transform update command (this: the command's scene info at +0, the
// new LocalToWorld at +0x10), which moves the scene info's proxy (+4; its LocalToWorld at +0x10). The engine also sets a
// new proxy's transform on the game thread when it adds a primitive; this command is the render thread's move of one
// already shown.
// __thiscall without stack arguments: the function ends in a plain ret.
using UpdatePrimitiveTransformFunction = void(__thiscall*)(void*);
static UpdatePrimitiveTransformFunction update_primitive_transform_trampoline = nullptr;

#ifndef NDEBUG
// The transform note's trace of a scene info this frame, emptied when it last held another frame.
static TransformTrace& FrameTransformTrace(std::uintptr_t scene_info) {
  TransformTrace& trace = resolve_state.transform_traces[scene_info][resolve_state.player_render & 1u];
  if (trace.frame != resolve_state.player_render) {
    trace = {.frame = resolve_state.player_render};
  }
  return trace;
}
#endif

static void __fastcall OnUpdatePrimitiveTransform(void* command, void*) {
  RunAtBoundary("out of memory in the transform update hook", [&]() {
    if (aa_resolving.load()) {
      const auto scene_info = EngineField<std::uintptr_t>(command, TRANSFORM_COMMAND_SCENE_INFO_FIELD);
#ifndef NDEBUG
      TransformTrace& trace = FrameTransformTrace(scene_info);
      ++trace.updates;
      trace.updates_after_draw += (trace.drawn_frame == resolve_state.player_render ? 1u : 0u);
#endif
      ProxyTransform& transform = resolve_state.proxy_transforms[scene_info];
      // A second update in one frame keeps the LocalToWorld and bounds last frame showed; the hook runs before the update
      // copies new bounds.
      if (transform.frame != resolve_state.player_render) {
        const auto* scene_info_object = reinterpret_cast<const void*>(scene_info);
        const auto* proxy = EngineField<const void*>(scene_info_object, SCENE_INFO_PROXY_FIELD);
        const auto origin = EngineField<std::array<float, 3>>(scene_info_object, SCENE_INFO_BOUNDS_ORIGIN_FIELD);
        transform = {.before = EngineField<std::array<float, 16>>(proxy, PROXY_LOCAL_TO_WORLD_FIELD),
                     .frame = resolve_state.player_render,
                     .bounds_before = ProxyTransform::BoundsBefore{
                         .position_and_radius = {origin[0], origin[1], origin[2], EngineField<float>(scene_info_object, SCENE_INFO_BOUNDS_RADIUS_FIELD)},
                         .extent = EngineField<std::array<float, 3>>(scene_info_object, SCENE_INFO_BOUNDS_EXTENT_FIELD)}};
      }
    }
  });
  update_primitive_transform_trampoline(command);
}

// The engine RHI's CPU copy of the constant buffer bound to a vertex (0), hull (1), domain (2) or pixel (3) shader's slot, as large
// as the bound buffer. Empty without the RHI or when the bound buffer is not that slot object's (one the engine binds
// whole).
static std::span<const float> RhiConstants(std::size_t stage, UINT slot, ID3D11Buffer* bound) {
  if (resolve_state.shader_state_rhi == nullptr || bound == nullptr) return {};
  const std::byte* const stage_buffers = static_cast<const std::byte*>(resolve_state.shader_state_rhi) + RHI_STAGE_BUFFERS[stage];
  if (static_cast<std::int32_t>(slot) >= EngineField<std::int32_t>(stage_buffers, RHI_STAGE_BUFFERS_COUNT_FIELD)) return {};
  const void* const constant_buffer = EngineField<const void* const*>(stage_buffers, RHI_STAGE_BUFFERS_SLOTS_FIELD)[slot];
  if (constant_buffer == nullptr) return {};
  ID3D11Buffer* const* const buffers = EngineField<ID3D11Buffer* const*>(constant_buffer, RHI_CONSTANT_BUFFER_D3D_BUFFERS_FIELD);
  ID3D11Buffer* const* const buffers_end = buffers + std::max(EngineField<std::int32_t>(constant_buffer, RHI_CONSTANT_BUFFER_D3D_BUFFER_COUNT_FIELD), 0);
  if (buffers == nullptr || std::find(buffers, buffers_end, bound) == buffers_end) return {};
  D3D11_BUFFER_DESC bound_desc = {};
  bound->GetDesc(&bound_desc);
  return {EngineField<const float*>(constant_buffer, RHI_CONSTANT_BUFFER_COPY_FIELD), bound_desc.ByteWidth / sizeof(float)};
}

// The engine's bytes of a bound constant buffer: the RHI's CPU copy of the slot, or for the RHI's slot 10 buffer the global
// it is filled from. Empty without either.
static std::span<const float> EngineConstants(std::size_t stage, UINT slot, ID3D11Buffer* bound) {
  const std::span<const float> rhi_copy = RhiConstants(stage, slot, bound);
  if (!rhi_copy.empty() || resolve_state.shader_state_rhi == nullptr || bound == nullptr || bound != EngineField<ID3D11Buffer*>(resolve_state.shader_state_rhi, RHI_SLOT_10_BUFFER)) {
    return rhi_copy;
  }
  D3D11_BUFFER_DESC bound_desc = {};
  bound->GetDesc(&bound_desc);
  if (bound_desc.ByteWidth > SLOT_10_CONSTANTS_BYTES) return {};
  return {reinterpret_cast<const float*>(game_image + SLOT_10_CONSTANTS_OFFSET), bound_desc.ByteWidth / sizeof(float)};
}

// BatmanAC.exe's base pass of one depth priority group in one view(group, view, flag), __thiscall on the scene renderer,
// ret 0Ch: before its draws it fills the slot 10 global for the group (0x996520, the global's only writer, called only
// here), which stays until this thread's next call. The group of this thread's last call, and whether it ran in a player
// render.
using RenderBasePassGroupFunction = std::uint32_t(__thiscall*)(void*, std::uint32_t, void*, std::uint32_t);
static RenderBasePassGroupFunction render_base_pass_group_trampoline = nullptr;
struct GroupFill {
  std::uint32_t group = 0u;
  bool player = false;
  std::uint64_t frame = UINT64_MAX;
};
static thread_local GroupFill last_group_fill;

static std::uint32_t __fastcall OnRenderBasePassGroup(void* renderer, void*, std::uint32_t group, void* view, std::uint32_t flag) {
  const bool player = render_bracket.render == SceneRender::PLAYER;
  const bool fills = *reinterpret_cast<const std::uint32_t*>(game_image + SLOT_10_FILL_GATE_OFFSET) == SLOT_10_FILL_GATE_VALUE;
  if (fills) {
    last_group_fill = {.group = group, .player = player, .frame = resolve_state.player_render};
  }
  const bool replaces_hbao = PrepareAmbientOcclusion(renderer, group, player);
  ambient_occlusion.replacing_hbao = replaces_hbao;
  const std::uint32_t result = render_base_pass_group_trampoline(renderer, group, view, flag);
  ambient_occlusion.replacing_hbao = false;
  if (replaces_hbao) {
    RunAmbientOcclusion(renderer);
  }
  if (aa_resolving.load() && player && fills) {
    RunAtBoundary("out of memory in the base pass group hook", [&]() {
      const std::uint64_t frame = resolve_state.player_render;
      GroupConstants& fill = resolve_state.group_constants[group][frame & 1u];
      const std::span global(reinterpret_cast<const float*>(game_image + SLOT_10_CONSTANTS_OFFSET), SLOT_10_CONSTANTS_BYTES / sizeof(float));
      // The group's base passes of other views in one render that fill other values leave no single fill a draw could
      // take.
      if (fill.frame == frame) {
        fill.ambiguous = fill.ambiguous || !std::ranges::equal(fill.values, global);
      } else {
        fill.ambiguous = false;
        fill.values.assign(global.begin(), global.end());
      }
      fill.frame = frame;
    });
  }
  return result;
}

// BatmanAC.exe's D3D11 RHI SetViewParameters(view, view-projection, three more), which every pass calls before its draws:
// it writes a view's per-view buffers into the RHI's CPU copies, VS b1 (the view-projection, the camera and the view's
// PreViewTranslation, 0x60 bytes), HS b4 (0xE0) and DS b5 (0x60), so every later draw on the thread reads that view
// until the next call. The record holds those values, the view's state (+4) and PreViewTranslation (+0x240), read at
// the call: the engine frees its views at the frame's end.
// __thiscall with five stack arguments: the function ends in ret 14h.
using SetViewParametersFunction = void(__thiscall*)(void*, void*, void*, void*, void*, void*);
static SetViewParametersFunction set_view_parameters_trampoline = nullptr;
struct EngineView {
  std::uintptr_t view_state = 0u;
  std::array<float, 3> translation = {};
  std::array<float, 24> view_rows = {};
  std::array<float, 56> hull_rows = {};
  std::array<float, 24> domain_rows = {};
  std::uint64_t frame = UINT64_MAX;
};
static thread_local EngineView engine_view;

// The view's projection (+0xA0) without the jitter the add-on wrote into it.
static Matrix4 UnjitteredProjection(const void* view, const WrittenJitter& jitter) {
  Matrix4 projection = EngineField<Matrix4>(view, VIEW_PROJECTION_MATRIX_FIELD);
  projection.m[8] -= jitter.ndc[0];
  projection.m[9] -= jitter.ndc[1];
  return projection;
}

static void __fastcall OnSetViewParameters(void* rhi, void*, void* view, void* view_projection, void* second, void* third, void* fourth) {
  std::optional<std::uintptr_t> set_view_caller;
  if (reinterpret_cast<std::uintptr_t>(_ReturnAddress()) == game_image + SET_VIEW_PARAMETERS_WRAPPER_RETURN_OFFSET) {
    set_view_caller = EngineField<std::uintptr_t>(_AddressOfReturnAddress(), SET_VIEW_WRAPPER_CALLER_STACK_OFFSET);
  }
  set_view_parameters_trampoline(rhi, view, view_projection, second, third, fourth);
  // The CPU copy of the RHI constant buffer in a stage's slot.
  auto cpu_copy = [&](std::size_t stage, UINT slot) {
    const void* const constant_buffer = EngineField<const void* const*>(static_cast<const std::byte*>(rhi) + RHI_STAGE_BUFFERS[stage], RHI_STAGE_BUFFERS_SLOTS_FIELD)[slot];
    return EngineField<float*>(constant_buffer, RHI_CONSTANT_BUFFER_COPY_FIELD);
  };
  std::memcpy(engine_view.view_rows.data(), cpu_copy(0u, 1u), sizeof(engine_view.view_rows));
  std::memcpy(engine_view.hull_rows.data(), cpu_copy(1u, 4u), sizeof(engine_view.hull_rows));
  std::memcpy(engine_view.domain_rows.data(), cpu_copy(2u, 5u), sizeof(engine_view.domain_rows));
  engine_view.view_state = EngineField<std::uintptr_t>(view, VIEW_STATE_FIELD);
  engine_view.translation = EngineField<std::array<float, 3>>(view, VIEW_PRE_VIEW_TRANSLATION_FIELD);
  engine_view.frame = resolve_state.player_render;

  // After this render's upscale the scene is unjittered: in the jittered views' buffers the draws that follow get the
  // view-projection (and in the hull shader's buffer the projection) without the jitter, so they land on it; the rest of
  // each buffer stays as the engine wrote it. The engine's own fields keep the jitter.
  if (set_view_caller == game_image + MATERIAL_EFFECT_SET_VIEW_RETURN_OFFSET) return;
  if (resolve_state.last_resolve_frame != resolve_state.player_render) return;
  std::optional<WrittenJitter> jitter;
  view_info_jitters.if_contains(reinterpret_cast<std::uintptr_t>(view), [&](const auto& entry) {
    const auto& [view_address, written] = entry;
    jitter = written;
  });
  if (!jitter.has_value()) return;
  const Matrix4 projection = UnjitteredProjection(view, *jitter);
  // +0x1C0 is +0x180 (the view matrix after PreViewTranslation) times the projection.
  const Matrix4 translated_view = EngineField<Matrix4>(view, VIEW_TRANSLATED_VIEW_MATRIX_FIELD);
  Matrix4 unjittered_view_projection = {};
  for (int row = 0; row < 4; ++row) {
    for (int column = 0; column < 4; ++column) {
      for (int k = 0; k < 4; ++k) {
        unjittered_view_projection.m[row * 4 + column] += translated_view.m[row * 4 + k] * projection.m[k * 4 + column];
      }
    }
  }
  // The engine's call marked these CPU copies; they are uploaded at the RHI's next commit of each slot.
  std::memcpy(cpu_copy(0u, 1u), unjittered_view_projection.m.data(), sizeof(Matrix4::m));
  std::memcpy(cpu_copy(1u, 4u) + 8u, unjittered_view_projection.m.data(), sizeof(Matrix4::m));
  std::memcpy(cpu_copy(1u, 4u) + 24u, projection.m.data(), sizeof(Matrix4::m));
  std::memcpy(cpu_copy(2u, 5u), unjittered_view_projection.m.data(), sizeof(Matrix4::m));
}

// The view records, by frame parity, of the view state a draw is drawn in: the state of the engine's last view setup this
// frame, whose view buffers the draw reads. Null without the engine hooks or when that view state has none (only the
// player's has one). The record outlives the lock: only its view state's end erases it, after the draws that read it.
static std::array<FamilyView, 2>* DrawViewStateViews() {
  if (set_view_parameters_trampoline == nullptr || engine_view.frame != resolve_state.player_render) return nullptr;
  const std::shared_lock lock(view_state_views.mutex);
  const auto found = view_state_views.views.find(engine_view.view_state);
  return (found != view_state_views.views.end() ? &found->second : nullptr);
}

// BatmanAC.exe's FSceneViewState destructor body, __thiscall on the view state: run by its deferred delete on the game
// thread after every render command that named it ran, or inside its Destroy off the game thread. Its record and view
// buffers end here.
static DestroyObjectFunction destroy_view_state_trampoline = nullptr;

static void __fastcall OnDestroyViewState(void* view_state, void*) {
  decltype(view_state_views.views)::node_type ended;
  {
    const std::unique_lock lock(view_state_views.mutex);
    ended = view_state_views.views.extract(reinterpret_cast<std::uintptr_t>(view_state));
#ifndef NDEBUG
    view_state_views.ended += (ended.empty() ? 0u : 1u);
#endif
  }
  if (!ended.empty()) {
    ReleaseViewStateViews(&ended.mapped());
  }
  destroy_view_state_trampoline(view_state);
}

// Whether the engine set up the material parameters of the draw's mesh element, in a view family that has the player's
// view this frame.
static bool IsPlayerViewDraw() {
  const std::uint64_t frame = resolve_state.player_render;
  const std::array<FamilyView, 2>* const views = DrawViewStateViews();
  return SetUpForDrawnMesh(next_scene_info.mesh) && views != nullptr && (*views)[frame & 1u].frame == frame;
}

// Whether the draw's view also has its family's recorded PreViewTranslation: its view buffers are then the ones a
// rebuild pairs with the family's recorded views and translation.
static bool HasFamilyTranslation() {
  const std::array<FamilyView, 2>* const views = DrawViewStateViews();
  return views != nullptr && engine_view.translation == (*views)[resolve_state.player_render & 1u].translation;
}

// A primitive's section: its scene info, the shaders, the bound index buffer and its offset (zero for a draw without
// indices), and the draw's index or vertex range.
// Where a draw's mesh lies: its index buffer, the offset into it, its first index and base vertex. The engine's draw from
// CPU data lands in ring buffers at new offsets every call: its mesh is its indices (hashed once per call) and vertex
// count, and the same ones from the engine are the same mesh, vertex for vertex.
static std::array<std::uint64_t, 4> MeshPlacement(std::uint64_t index_buffer, std::uint64_t index_offset, const DrawArguments& draw) {
  if (cpu_data_draw.indices == nullptr) {
    return {index_buffer, index_offset, static_cast<std::uint64_t>(draw.first), static_cast<std::uint64_t>(static_cast<std::uint32_t>(draw.base_vertex))};
  }
  if (!cpu_data_draw.indices_hash.has_value()) {
    std::uint64_t hash = FNV1A_OFFSET_BASIS;
    for (const std::byte index_byte : std::span(cpu_data_draw.indices, static_cast<std::size_t>(draw.count) * cpu_data_draw.index_stride)) {
      hash = Fnv1a(hash, static_cast<std::uint64_t>(index_byte));
    }
    cpu_data_draw.indices_hash = hash;
  }
  return {*cpu_data_draw.indices_hash, cpu_data_draw.vertex_count, 0u, 0u};
}

static std::uint64_t PrimitiveKey(std::uintptr_t scene_info, std::uint32_t vertex_shader, std::uint32_t hull_shader, std::uint32_t domain_shader, std::uint64_t index_buffer,
                                  std::uint64_t index_offset, const DrawArguments& draw) {
  std::uint64_t key = FNV1A_OFFSET_BASIS;
  const auto [mesh_buffer, mesh_offset, mesh_first, mesh_base_vertex] = MeshPlacement(index_buffer, index_offset, draw);
  for (std::uint64_t value : {static_cast<std::uint64_t>(scene_info), static_cast<std::uint64_t>(vertex_shader), static_cast<std::uint64_t>(hull_shader),
                              static_cast<std::uint64_t>(domain_shader), mesh_buffer, mesh_offset, mesh_first, static_cast<std::uint64_t>(draw.count), mesh_base_vertex}) {
    key = Fnv1a(key, value);
  }
  return key;
}

// Uploads whole constant buffer values into an add-on constant buffer of their size, made or remade to fit; false, with
// the failure warned once, when it cannot be made.
[[nodiscard]] static bool UploadConstants(ID3D11DeviceContext* context, std::span<const float> values, ID3D11Buffer** buffer, std::string_view failure) {
  // Constant buffers are whole rows of four.
  assert(!values.empty() && values.size() % 4u == 0u);
  const auto bytes = static_cast<UINT>(values.size_bytes());
  if (*buffer != nullptr) {
    D3D11_BUFFER_DESC kept_desc = {};
    (*buffer)->GetDesc(&kept_desc);
    if (kept_desc.ByteWidth != bytes) {
      (*buffer)->Release();
      *buffer = nullptr;
    }
  }
  if (*buffer == nullptr) {
    ID3D11Device* device = nullptr;
    context->GetDevice(&device);
    const D3D11_BUFFER_DESC created_desc = {.ByteWidth = bytes, .Usage = D3D11_USAGE_DEFAULT, .BindFlags = D3D11_BIND_CONSTANT_BUFFER};
    const HRESULT result = device->CreateBuffer(&created_desc, nullptr, buffer);
    device->Release();
    if (FAILED(result)) {
      WarnOnce(failure, result);
      return false;
    }
  }
  context->UpdateSubresource(*buffer, 0u, nullptr, values.data(), 0u, 0u);
  return true;
}

}  // namespace batmanac::upscaling
