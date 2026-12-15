/*
 * Copyright (C) 2026 boostedwarr
 * SPDX-License-Identifier: MIT
 */

#ifndef SRC_GAMES_BATMANAC_PHYSX_BRIDGE_BRIDGE_PROTOCOL_H_
#define SRC_GAMES_BATMANAC_PHYSX_BRIDGE_BRIDGE_PROTOCOL_H_

#include <cstddef>
#include <cstdint>

// Shared between the add-on (32-bit game process), which records PhysX's CUDA work, and the 64-bit host, which runs it
// on D3D12 through NVAPI. Use only fixed-width fields, so that both see the same layout.
// The mapping contains, in this order:
// - the header
// - the command array
// - the upload arena (host-to-device data and launch parameters)
// - the download arena (device-to-host data)
// - the registration arena (PhysXCore's CUDA registrations)
namespace batmanac::physx_bridge {

inline constexpr std::uint32_t PROTOCOL_VERSION = 2u;
inline constexpr std::uint32_t COMMAND_CAPACITY = 16384u;
inline constexpr std::uint32_t UPLOAD_ARENA_BYTES = 32u << 20u;
inline constexpr std::uint32_t DOWNLOAD_ARENA_BYTES = 16u << 20u;
inline constexpr std::uint32_t REGISTRATION_ARENA_BYTES = 16u << 20u;
inline constexpr std::uint32_t BATCH_RING_SIZE = 8u;
// CUDA limit for kernel parameters.
inline constexpr std::uint32_t MAX_PARAMETER_BYTES = 4096u;
// Maximum size of the device range that the host mirrors.
inline constexpr std::uint32_t MAX_SPAN_BYTES = 512u << 20u;

enum class HostState : std::uint32_t {
  STARTING = 0u,
  READY = 1u,
  FAILED = 2u,
};

enum class CommandType : std::uint32_t {
  // Sets the mirrored range to [device_address, other_device_address). Always a batch's first command.
  SET_SPAN = 0u,
  // Copies bytes from the upload arena at arena_offset to device_address.
  UPLOAD = 1u,
  // Copies bytes from other_device_address to device_address.
  COPY = 2u,
  // Copies bytes from other_device_address to the download arena at arena_offset.
  DOWNLOAD = 3u,
  // Sets bytes at device_address to value (one byte).
  FILL = 4u,
  // Sets the slot of texture `registration` to the TextureSlot at arena_offset.
  TEXTURE_SLOT = 5u,
  // Launches kernel `registration` with the grid, block and dynamic shared bytes. Its parameters are bytes long at
  // arena_offset, and value is its LaunchVariant.
  LAUNCH = 6u,
};

// A LAUNCH command's `value`, which selects how the lifted kernel reads its texture references.
enum class LaunchVariant : std::uint32_t {
  READ_ONLY_TEXTURE_LOADS = 0u,
  COHERENT_TEXTURE_LOADS = 1u,
};

enum class RegistrationKind : std::uint32_t {
  // A fatbin container of PTX.
  MODULE = 0u,
  KERNEL = 1u,
  TEXTURE = 2u,
  VARIABLE = 3u,
};

// One of PhysXCore's CUDA registrations. The registration arena holds header.registration_count of these, every MODULE
// first, followed by the data they point at. That data is a module's fatbin container, or the device name of a kernel,
// texture reference or variable (no terminator).
// Kernels, textures and variables are each numbered in order within their kind. A LAUNCH or TEXTURE_SLOT command's
// `registration` is that number.
struct Registration {
  RegistrationKind kind;
  // The module's number among the MODULE records. For a MODULE record, the number of that record.
  std::uint32_t module;
  std::uint32_t data_offset;
  std::uint32_t data_bytes;
  // A variable's device address and size, read from CUDA.
  std::uint32_t device_address;
  std::uint32_t size;
};
static_assert(sizeof(Registration) == 24u, "the add-on and the 64-bit host must see the same Registration layout");

struct Command {
  CommandType type;
  std::uint32_t registration;
  std::uint32_t device_address;
  std::uint32_t other_device_address;
  std::uint32_t arena_offset;
  std::uint32_t bytes;
  std::uint32_t value;
  std::uint32_t grid[3];
  std::uint32_t block[3];
  std::uint32_t shared_bytes;
};
static_assert(sizeof(Command) == 56u, "the add-on and the 64-bit host must see the same Command layout");

// What a texture reference reads: `count` elements of `channels` 32-bit values from `device_address`. A fetch outside
// [0, count) and an unbound reference (count 0) read zeros.
struct TextureSlot {
  std::uint32_t device_address;
  std::uint32_t count;
  std::uint32_t channels;
  std::uint32_t reserved;
};
static_assert(sizeof(TextureSlot) == 16u, "the lifted PTX reads 16-byte texture slots");

// One submitted batch: commands [first_command, first_command + command_count) and the arena ranges it uses.
struct Batch {
  std::uint32_t first_command;
  std::uint32_t command_count;
  std::uint32_t upload_begin;
  std::uint32_t upload_end;
  std::uint32_t download_begin;
  std::uint32_t download_end;
};

struct SharedHeader {
  std::uint32_t protocol_version;
  // Written by the add-on before it starts the host.
  std::uint32_t adapter_luid_low;
  std::int32_t adapter_luid_high;
  std::uint32_t registration_count;
  // Written by the host.
  HostState host_state;
  std::int32_t host_error;
  // Why the host failed, null-terminated.
  char host_status[128];
  // Batches are numbered from 1. Batch n's ranges are in batches[n % BATCH_RING_SIZE]. The add-on increments
  // kicked_batches after writing a batch. The host increments completed_batches once its downloads are in the arena.
  std::uint32_t kicked_batches;
  std::uint32_t completed_batches;
  Batch batches[BATCH_RING_SIZE];
};
static_assert(sizeof(SharedHeader) == 352u && offsetof(SharedHeader, kicked_batches) == 152u,
              "the add-on and the 64-bit host must see the same SharedHeader layout");

inline constexpr std::uint32_t COMMANDS_OFFSET = (static_cast<std::uint32_t>(sizeof(SharedHeader)) + 4095u) & ~4095u;
inline constexpr std::uint32_t UPLOAD_ARENA_OFFSET = COMMANDS_OFFSET + COMMAND_CAPACITY * static_cast<std::uint32_t>(sizeof(Command));
inline constexpr std::uint32_t DOWNLOAD_ARENA_OFFSET = UPLOAD_ARENA_OFFSET + UPLOAD_ARENA_BYTES;
inline constexpr std::uint32_t REGISTRATION_ARENA_OFFSET = DOWNLOAD_ARENA_OFFSET + DOWNLOAD_ARENA_BYTES;
inline constexpr std::uint32_t MAPPING_BYTES = REGISTRATION_ARENA_OFFSET + REGISTRATION_ARENA_BYTES;

// Prefixes of kernel object names. The game process id is appended.
inline constexpr const wchar_t* MAPPING_NAME = L"Local\\batmanac_physx_bridge_";
inline constexpr const wchar_t* KICK_EVENT_NAME = L"Local\\batmanac_physx_kick_";
inline constexpr const wchar_t* DONE_EVENT_NAME = L"Local\\batmanac_physx_done_";
// Second command-line argument of the host, after the game process id.
inline constexpr const wchar_t* HOST_MODE_ARGUMENT = L"physx";

}  // namespace batmanac::physx_bridge

#endif  // SRC_GAMES_BATMANAC_PHYSX_BRIDGE_BRIDGE_PROTOCOL_H_
