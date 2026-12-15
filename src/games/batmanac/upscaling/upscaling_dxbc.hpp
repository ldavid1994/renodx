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
#include <cstring>
#include <span>
#include <vector>

// Reads the game's shader bytecode: DXBC containers and their programs' instructions and operands.
namespace batmanac::upscaling::dxbc {

constexpr std::uint32_t DXBC_MAGIC = 0x43425844u;
constexpr std::uint32_t SHEX_FOURCC = 0x58454853u;
constexpr std::uint32_t SHDR_FOURCC = 0x52444853u;
constexpr std::uint32_t ISGN_FOURCC = 0x4E475349u;
constexpr std::uint32_t OSGN_FOURCC = 0x4E47534Fu;
constexpr std::uint32_t OSG5_FOURCC = 0x3547534Fu;
constexpr std::uint32_t PCSG_FOURCC = 0x47534350u;

constexpr std::uint32_t TEMP_OPERAND = 0u;
constexpr std::uint32_t INPUT_OPERAND = 1u;
constexpr std::uint32_t OUTPUT_OPERAND = 2u;
constexpr std::uint32_t INDEXABLE_TEMP_OPERAND = 3u;
constexpr std::uint32_t IMMEDIATE32_OPERAND = 4u;
constexpr std::uint32_t IMMEDIATE64_OPERAND = 5u;
constexpr std::uint32_t CONSTANT_BUFFER_OPERAND = 8u;
constexpr std::uint32_t INPUT_CONTROL_POINT_OPERAND = 25u;
constexpr std::uint32_t OUTPUT_CONTROL_POINT_OPERAND = 26u;
constexpr std::uint32_t INPUT_PATCH_CONSTANT_OPERAND = 27u;

constexpr std::uint32_t BREAK_OPCODE = 2u;
constexpr std::uint32_t BREAKC_OPCODE = 3u;
constexpr std::uint32_t CALL_OPCODE = 4u;
constexpr std::uint32_t CALLC_OPCODE = 5u;
constexpr std::uint32_t CASE_OPCODE = 6u;
constexpr std::uint32_t CONTINUE_OPCODE = 7u;
constexpr std::uint32_t CONTINUEC_OPCODE = 8u;
constexpr std::uint32_t DEFAULT_OPCODE = 10u;
constexpr std::uint32_t ELSE_OPCODE = 18u;
constexpr std::uint32_t ENDIF_OPCODE = 21u;
constexpr std::uint32_t ENDLOOP_OPCODE = 22u;
constexpr std::uint32_t ENDSWITCH_OPCODE = 23u;
constexpr std::uint32_t IF_OPCODE = 31u;
constexpr std::uint32_t IMUL_OPCODE = 38u;
constexpr std::uint32_t LABEL_OPCODE = 44u;
constexpr std::uint32_t LOOP_OPCODE = 48u;
constexpr std::uint32_t CUSTOMDATA_OPCODE = 53u;
constexpr std::uint32_t NOP_OPCODE = 58u;
constexpr std::uint32_t RET_OPCODE = 62u;
constexpr std::uint32_t RETC_OPCODE = 63u;
constexpr std::uint32_t SWITCH_OPCODE = 76u;
constexpr std::uint32_t SINCOS_OPCODE = 77u;
constexpr std::uint32_t UDIV_OPCODE = 78u;
constexpr std::uint32_t UMUL_OPCODE = 81u;
constexpr std::uint32_t DCL_CONSTANT_BUFFER_OPCODE = 89u;
constexpr std::uint32_t DCL_INDEX_RANGE_OPCODE = 91u;
constexpr std::uint32_t DCL_INPUT_OPCODE = 95u;
constexpr std::uint32_t DCL_INPUT_SGV_OPCODE = 96u;
constexpr std::uint32_t DCL_INPUT_SIV_OPCODE = 97u;
constexpr std::uint32_t DCL_INPUT_PS_SIV_OPCODE = 100u;
constexpr std::uint32_t DCL_OUTPUT_OPCODE = 101u;
constexpr std::uint32_t DCL_OUTPUT_SIV_OPCODE = 103u;
constexpr std::uint32_t DCL_TEMPS_OPCODE = 104u;
constexpr std::uint32_t DCL_INDEXABLE_TEMP_OPCODE = 105u;
constexpr std::uint32_t HS_DECLS_OPCODE = 113u;
constexpr std::uint32_t HS_CONTROL_POINT_PHASE_OPCODE = 114u;
constexpr std::uint32_t HS_FORK_PHASE_OPCODE = 115u;
constexpr std::uint32_t HS_JOIN_PHASE_OPCODE = 116u;
constexpr std::uint32_t INTERFACE_CALL_OPCODE = 120u;
constexpr std::uint32_t UADDC_OPCODE = 132u;
constexpr std::uint32_t USUBB_OPCODE = 133u;
constexpr std::uint32_t SWAPC_OPCODE = 142u;
constexpr std::uint32_t FIRST_UAV_DECLARATION_OPCODE = 156u;
constexpr std::uint32_t LAST_UAV_DECLARATION_OPCODE = 160u;
// The SV_Position system value in a signature element or a system-value declaration.
constexpr std::uint32_t POSITION_VALUE = 1u;
// Number of registers in one interface between shader stages.
constexpr std::uint32_t INTERFACE_REGISTERS = 32u;

// Returns a container's chunk with its header (fourcc, size in bytes), or an empty span when there is none.
inline std::span<const std::uint32_t> FindChunk(std::span<const std::uint32_t> container, std::uint32_t fourcc) {
  if (container.size() <= 8u || container[0] != DXBC_MAGIC) return {};
  for (std::uint32_t chunk = 0u; chunk < container[7] && 8u + chunk < container.size(); ++chunk) {
    const std::size_t start = container[8u + chunk] / sizeof(std::uint32_t);
    if (start + 2u > container.size() || container[start] != fourcc) continue;
    const std::size_t chunk_tokens = 2u + container[start + 1u] / sizeof(std::uint32_t);
    if (start + chunk_tokens > container.size()) return {};
    return container.subspan(start, chunk_tokens);
  }
  return {};
}

// Returns the container's program chunk (SHEX, or SHDR for shader model 4), or an empty span when there is none.
inline std::span<const std::uint32_t> FindProgram(std::span<const std::uint32_t> container) {
  const std::span<const std::uint32_t> program = FindChunk(container, SHEX_FOURCC);
  return (program.empty() ? FindChunk(container, SHDR_FOURCC) : program);
}

// Visits a program chunk's instructions (index of the opcode token in the chunk, opcode, length in tokens) while visit
// returns true. The chunk header is followed by the program's version and its length in tokens.
template <typename Visit>
void ForEachInstruction(std::span<const std::uint32_t> program, const Visit& visit) {
  if (program.size() < 4u) return;
  const std::size_t program_end = std::min<std::size_t>(program.size(), 2u + program[3]);
  for (std::size_t t = 4u; t < program_end;) {
    const std::uint32_t opcode = program[t] & 0x7FFu;
    std::uint32_t length = (program[t] >> 24u) & 0x7Fu;
    if (opcode == CUSTOMDATA_OPCODE && t + 1u < program_end) {
      length = program[t + 1u];
    }
    if (length == 0u || t + length > program_end || !visit(t, opcode, length)) return;
    t += length;
  }
}

// Returns the position of the first token after a token and its extended tokens.
inline std::size_t SkipExtended(std::span<const std::uint32_t> code, std::size_t t) {
  while ((code[t] >> 31u) != 0u) {
    ++t;
  }
  return t + 1u;
}

inline std::uint32_t OperandType(std::span<const std::uint32_t> code, std::size_t position) {
  return (code[position] >> 12u) & 0xFFu;
}

// Walks the operand at position: its token and extended tokens, its indices and its immediate values. A relative index
// is itself an operand and is walked first. Returns the operand's length in tokens.
// visit(operand position, index, position of the index's immediate part or SIZE_MAX) is called for each index of this
// operand and of the operands in its relative indices.
template <typename Visit>
std::size_t WalkOperand(std::span<const std::uint32_t> code, std::size_t position, const Visit& visit) {
  const std::uint32_t token = code[position];
  std::size_t t = SkipExtended(code, position);
  for (std::uint32_t index = 0u; index < ((token >> 20u) & 3u); ++index) {
    const std::uint32_t representation = (token >> (22u + 3u * index)) & 7u;
    std::size_t immediate = SIZE_MAX;
    if (representation == 0u || representation == 3u) {
      immediate = t++;
    } else if (representation == 1u || representation == 4u) {
      t += 2u;
    }
    if (representation >= 2u) {
      t += WalkOperand(code, t, visit);
    }
    visit(position, index, immediate);
  }
  const std::uint32_t type = OperandType(code, position);
  if (type == IMMEDIATE32_OPERAND || type == IMMEDIATE64_OPERAND) {
    const std::uint32_t components = ((token & 3u) == 2u ? 4u : (token & 3u));
    t += components * (type == IMMEDIATE32_OPERAND ? 1u : 2u);
  }
  return t - position;
}


// Builds a container from the given chunks in order. The runtime validates its checksum, which is MD5's block function
// over everything after the checksum. The last block starts with the length in bits and ends with (bits >> 2) | 1.
inline std::vector<std::uint8_t> BuildContainer(const std::vector<std::span<const std::uint32_t>>& chunks) {
  std::vector<std::uint32_t> container = {dxbc::DXBC_MAGIC, 0u, 0u, 0u, 0u, 1u, 0u, static_cast<std::uint32_t>(chunks.size())};
  std::size_t chunk_offset = container.size() + chunks.size();
  for (const std::span<const std::uint32_t>& chunk : chunks) {
    container.push_back(static_cast<std::uint32_t>(chunk_offset * sizeof(std::uint32_t)));
    chunk_offset += chunk.size();
  }
  for (const std::span<const std::uint32_t>& chunk : chunks) {
    container.insert(container.end(), chunk.begin(), chunk.end());
  }
  container[6] = static_cast<std::uint32_t>(container.size() * sizeof(std::uint32_t));

  constexpr std::array<std::uint32_t, 64> SINES = {
      0xD76AA478u, 0xE8C7B756u, 0x242070DBu, 0xC1BDCEEEu, 0xF57C0FAFu, 0x4787C62Au, 0xA8304613u, 0xFD469501u,
      0x698098D8u, 0x8B44F7AFu, 0xFFFF5BB1u, 0x895CD7BEu, 0x6B901122u, 0xFD987193u, 0xA679438Eu, 0x49B40821u,
      0xF61E2562u, 0xC040B340u, 0x265E5A51u, 0xE9B6C7AAu, 0xD62F105Du, 0x02441453u, 0xD8A1E681u, 0xE7D3FBC8u,
      0x21E1CDE6u, 0xC33707D6u, 0xF4D50D87u, 0x455A14EDu, 0xA9E3E905u, 0xFCEFA3F8u, 0x676F02D9u, 0x8D2A4C8Au,
      0xFFFA3942u, 0x8771F681u, 0x6D9D6122u, 0xFDE5380Cu, 0xA4BEEA44u, 0x4BDECFA9u, 0xF6BB4B60u, 0xBEBFBC70u,
      0x289B7EC6u, 0xEAA127FAu, 0xD4EF3085u, 0x04881D05u, 0xD9D4D039u, 0xE6DB99E5u, 0x1FA27CF8u, 0xC4AC5665u,
      0xF4292244u, 0x432AFF97u, 0xAB9423A7u, 0xFC93A039u, 0x655B59C3u, 0x8F0CCC92u, 0xFFEFF47Du, 0x85845DD1u,
      0x6FA87E4Fu, 0xFE2CE6E0u, 0xA3014314u, 0x4E0811A1u, 0xF7537E82u, 0xBD3AF235u, 0x2AD7D2BBu, 0xEB86D391u};
  constexpr std::array<std::array<int, 4>, 4> SHIFTS = {{{7, 12, 17, 22}, {5, 9, 14, 20}, {4, 11, 16, 23}, {6, 10, 15, 21}}};
  std::array<std::uint32_t, 4> state = {0x67452301u, 0xEFCDAB89u, 0x98BADCFEu, 0x10325476u};
  auto transform = [&](const std::array<std::uint32_t, 16>& block) {
    auto [a, b, c, d] = state;
    for (std::uint32_t i = 0u; i < 64u; ++i) {
      std::uint32_t mixed = 0u;
      std::uint32_t word = 0u;
      switch (i / 16u) {
        case 0u:
          mixed = (b & c) | (~b & d);
          word = i;
          break;
        case 1u:
          mixed = (d & b) | (~d & c);
          word = (5u * i + 1u) % 16u;
          break;
        case 2u:
          mixed = b ^ c ^ d;
          word = (3u * i + 5u) % 16u;
          break;
        default:
          mixed = c ^ (b | ~d);
          word = (7u * i) % 16u;
          break;
      }
      const std::uint32_t rotated = std::rotl(mixed + a + SINES[i] + block[word], SHIFTS[i / 16u][i % 4u]);
      a = d;
      d = c;
      c = b;
      b += rotated;
    }
    state = {state[0] + a, state[1] + b, state[2] + c, state[3] + d};
  };
  const std::span<const std::uint32_t> hashed = std::span<const std::uint32_t>(container).subspan(5u);
  const auto bits = static_cast<std::uint32_t>(hashed.size() * 32u);
  const std::size_t full_blocks_end = hashed.size() - hashed.size() % 16u;
  const std::size_t remainder = hashed.size() - full_blocks_end;
  std::array<std::uint32_t, 16> block = {};
  for (std::size_t t = 0u; t < full_blocks_end; t += 16u) {
    std::copy_n(hashed.begin() + t, 16u, block.begin());
    transform(block);
  }
  block = {};
  if (remainder >= 14u) {
    std::copy_n(hashed.begin() + full_blocks_end, remainder, block.begin());
    if (remainder < 16u) {
      block[remainder] = 0x80u;
    }
    transform(block);
    block = {};
    block[0] = bits;
  } else {
    block[0] = bits;
    std::copy_n(hashed.begin() + full_blocks_end, remainder, block.begin() + 1);
    block[1u + remainder] = 0x80u;
  }
  block[15] = (bits >> 2u) | 1u;
  transform(block);
  std::copy(state.begin(), state.end(), container.begin() + 1);
  const auto* bytes = reinterpret_cast<const std::uint8_t*>(container.data());
  return std::vector<std::uint8_t>(bytes, bytes + container.size() * sizeof(std::uint32_t));
}
// Returns an add-on pixel shader that reads SV_Position from v0, changed to read it from the register where the game's
// last vertex processing stage writes SV_Position. The input signature element, the declaration and all reads are
// moved.
inline std::vector<std::uint8_t> MovePositionInput(std::span<const std::uint8_t> code, std::uint32_t position_register) {
  std::vector<std::uint32_t> tokens(code.size() / sizeof(std::uint32_t));
  std::memcpy(tokens.data(), code.data(), tokens.size() * sizeof(std::uint32_t));
  const std::span<const std::uint32_t> inputs = FindChunk(tokens, ISGN_FOURCC);
  for (std::uint32_t e = 0u; inputs.size() >= 4u && e < inputs[2]; ++e) {
    if (inputs[4u + e * 6u + 2u] == POSITION_VALUE) {
      tokens[static_cast<std::size_t>(inputs.data() - tokens.data()) + 4u + e * 6u + 4u] = position_register;
    }
  }
  const std::span<const std::uint32_t> program = FindProgram(tokens);
  const std::size_t program_start = static_cast<std::size_t>(program.data() - tokens.data());
  ForEachInstruction(program, [&](std::size_t t, std::uint32_t opcode, std::uint32_t length) {
    const std::size_t end = t + length;
    for (std::size_t operand = SkipExtended(program, t); operand < end;) {
      operand += WalkOperand(program, operand, [&](std::size_t position, std::uint32_t index, std::size_t immediate) {
        if (OperandType(program, position) == INPUT_OPERAND && index == 0u && immediate != SIZE_MAX && program[immediate] == 0u) {
          tokens[program_start + immediate] = position_register;
        }
      });
      // A declaration has only one operand, the first. The remaining tokens are values.
      if (opcode == DCL_INPUT_PS_SIV_OPCODE) break;
    }
    return true;
  });
  std::vector<std::span<const std::uint32_t>> chunks;
  for (std::uint32_t chunk = 0u; chunk < tokens[7]; ++chunk) {
    const std::size_t start = tokens[8u + chunk] / sizeof(std::uint32_t);
    chunks.push_back(std::span<const std::uint32_t>(tokens).subspan(start, 2u + tokens[start + 1u] / sizeof(std::uint32_t)));
  }
  return BuildContainer(chunks);
}
}  // namespace batmanac::upscaling::dxbc
