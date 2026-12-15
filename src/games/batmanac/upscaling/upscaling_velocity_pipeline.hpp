/*
 * Copyright (C) 2026 boostedwarr
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <d3d11.h>
#include <Windows.h>

#include <algorithm>
#include <array>
#include <bitset>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <format>
#include <initializer_list>
#include <ranges>
#include <shared_mutex>
#include <span>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include <embed/shaders.h>
#include <include/reshade.hpp>

#include "./upscaling_dxbc.hpp"
#include "./upscaling_types.hpp"
#include "./upscaling_state.hpp"

namespace batmanac::upscaling {

// Returns the velocity copies of a tessellated draw's vertex, hull and domain shaders, built at the first draw that
// uses the three together. The copies are null when they do not fit or cannot be created.
[[nodiscard]] static const VelocityPipeline* GetOrCreateVelocityPipeline(ID3D11DeviceContext* context, std::uint32_t vertex_shader, std::uint32_t hull_shader_hash,
                                                                         std::uint32_t domain_shader_hash) {
  std::uint64_t pipeline_key = FNV1A_OFFSET_BASIS;
  for (std::uint64_t hash : {vertex_shader, hull_shader_hash, domain_shader_hash}) {
    pipeline_key = Fnv1a(pipeline_key, hash);
  }
  auto [entry, built] = resolve_state.velocity_pipelines.try_emplace(pipeline_key);
  VelocityPipeline& pipeline = entry->second;
  if (!built) return &pipeline;
  std::array<std::vector<std::uint8_t>, 3> game_codes;
  {
    const std::shared_lock lock(motion_shaders.mutex);
    if (const auto found = motion_shaders.vertex_shaders.find(vertex_shader); found != motion_shaders.vertex_shaders.end()) {
      game_codes[0] = found->second.code;
    }
    if (const auto found = motion_shaders.hull_shaders.find(hull_shader_hash); found != motion_shaders.hull_shaders.end()) {
      game_codes[1] = found->second.code;
    }
    if (const auto found = motion_shaders.domain_shaders.find(domain_shader_hash); found != motion_shaders.domain_shaders.end()) {
      game_codes[2] = found->second.code;
    }
  }
  // Build the copies. Each program's body (and each hull shader phase's) runs a second time for last frame, with these
  // changes:
  // - Its temps are placed after the original ones.
  // - Its constant buffers are read from free slots, where last frame's copies are bound.
  // - The registers that carry last frame's shape to the position (traced back from the domain shader's SV_Position)
  //   move to registers that neither side of each interface uses.
  // The domain shader copy writes only SV_Position, this frame's clip position and last frame's clip position.
  static constexpr std::uint32_t NO_REGISTER = UINT32_MAX;
  auto is_declaration = [](std::uint32_t opcode) {
    return opcode == dxbc::CUSTOMDATA_OPCODE || (opcode >= 88u && opcode <= 106u) || (opcode >= 143u && opcode <= 162u) || opcode == 206u;
  };
  // Returns how many of an instruction's leading operands it writes. Control flow writes none.
  auto destinations = [](std::uint32_t opcode) -> std::size_t {
    switch (opcode) {
      case dxbc::BREAK_OPCODE:
      case dxbc::BREAKC_OPCODE:
      case dxbc::CASE_OPCODE:
      case dxbc::CONTINUE_OPCODE:
      case dxbc::CONTINUEC_OPCODE:
      case dxbc::DEFAULT_OPCODE:
      case dxbc::ELSE_OPCODE:
      case dxbc::ENDIF_OPCODE:
      case dxbc::ENDLOOP_OPCODE:
      case dxbc::ENDSWITCH_OPCODE:
      case dxbc::IF_OPCODE:
      case dxbc::LOOP_OPCODE:
      case dxbc::NOP_OPCODE:
      case dxbc::RET_OPCODE:
      case dxbc::SWITCH_OPCODE:
        return 0u;
      case dxbc::IMUL_OPCODE:
      case dxbc::SINCOS_OPCODE:
      case dxbc::UDIV_OPCODE:
      case dxbc::UMUL_OPCODE:
      case dxbc::UADDC_OPCODE:
      case dxbc::USUBB_OPCODE:
      case dxbc::SWAPC_OPCODE:
        return 2u;
      default:
        return 1u;
    }
  };
  struct Instruction {
    std::size_t start;
    std::uint32_t opcode;
    std::uint32_t length;
  };
  // A run of instructions: a vertex or domain shader's program, a hull shader's declarations, or one hull shader phase.
  // Declarations come first. The body, if any, starts at body and ends at the section's only ret.
  struct Section {
    std::size_t first = 0u;
    std::size_t body = 0u;
    std::size_t end = 0u;
  };
  struct Program {
    std::span<const std::uint32_t> tokens;
    std::span<const std::uint32_t> code;
    std::vector<Instruction> instructions;
    std::vector<Section> sections;
    std::array<bool, VERTEX_CONSTANT_SLOTS> read_slots = {};
    std::bitset<dxbc::INTERFACE_REGISTERS> system_inputs;
    std::uint32_t position_register = NO_REGISTER;
  };
  bool supported = std::ranges::none_of(game_codes, [](const std::vector<std::uint8_t>& code) { return code.empty(); });
  std::array<Program, 3> programs;
  for (std::size_t stage = 0u; stage < programs.size() && supported; ++stage) {
    Program& program = programs[stage];
    program.tokens = std::span(reinterpret_cast<const std::uint32_t*>(game_codes[stage].data()), game_codes[stage].size() / sizeof(std::uint32_t));
    program.code = dxbc::FindProgram(program.tokens);
    dxbc::ForEachInstruction(program.code, [&](std::size_t t, std::uint32_t opcode, std::uint32_t length) {
      program.instructions.push_back({.start = t, .opcode = opcode, .length = length});
      return true;
    });
    for (const Instruction& instruction : program.instructions) {
      const std::uint32_t operand_register = (instruction.length > 2u ? program.code[instruction.start + 2u] : 0u);
      switch (instruction.opcode) {
        case dxbc::CALL_OPCODE:
        case dxbc::CALLC_OPCODE:
        case dxbc::LABEL_OPCODE:
        case dxbc::RETC_OPCODE:
        case dxbc::INTERFACE_CALL_OPCODE:
        case dxbc::HS_FORK_PHASE_OPCODE:
          supported = false;
          break;
        case dxbc::DCL_CONSTANT_BUFFER_OPCODE:
          if (operand_register < program.read_slots.size()) {
            program.read_slots[operand_register] = true;
          } else {
            supported = false;
          }
          break;
        case dxbc::DCL_INPUT_SGV_OPCODE:
        case dxbc::DCL_INPUT_SIV_OPCODE:
          if (dxbc::OperandType(program.code, instruction.start + 1u) == dxbc::INPUT_OPERAND && operand_register < dxbc::INTERFACE_REGISTERS) {
            program.system_inputs.set(operand_register);
          }
          break;
        case dxbc::DCL_OUTPUT_SIV_OPCODE:
          if (program.code[instruction.start + 3u] == dxbc::POSITION_VALUE) {
            program.position_register = operand_register;
          }
          break;
        default:
          supported = supported && !(instruction.opcode >= dxbc::FIRST_UAV_DECLARATION_OPCODE && instruction.opcode <= dxbc::LAST_UAV_DECLARATION_OPCODE);
          break;
      }
    }
    for (std::size_t first = 0u; first < program.instructions.size();) {
      Section section = {.first = first, .end = first + 1u};
      while (section.end < program.instructions.size() && program.instructions[section.end].opcode != dxbc::HS_DECLS_OPCODE
             && program.instructions[section.end].opcode != dxbc::HS_CONTROL_POINT_PHASE_OPCODE && program.instructions[section.end].opcode != dxbc::HS_JOIN_PHASE_OPCODE) {
        ++section.end;
      }
      const std::uint32_t first_opcode = program.instructions[first].opcode;
      section.body = first + ((first_opcode == dxbc::HS_DECLS_OPCODE || first_opcode == dxbc::HS_CONTROL_POINT_PHASE_OPCODE || first_opcode == dxbc::HS_JOIN_PHASE_OPCODE) ? 1u : 0u);
      while (section.body < section.end && is_declaration(program.instructions[section.body].opcode)) {
        ++section.body;
      }
      if (first_opcode == dxbc::HS_DECLS_OPCODE) {
        section.body = section.end;
      }
      if (section.body < section.end) {
        const auto body = std::span(program.instructions).subspan(section.body, section.end - section.body);
        supported = supported && body.back().opcode == dxbc::RET_OPCODE && std::ranges::none_of(body.first(body.size() - 1u), [&](const Instruction& instruction) {
                      return instruction.opcode == dxbc::RET_OPCODE || instruction.opcode == dxbc::CUSTOMDATA_OPCODE;
                    });
      }
      program.sections.push_back(section);
      first = section.end;
    }
  }
  Program& vertex = programs[0];
  Program& hull = programs[1];
  Program& domain = programs[2];
  const auto find_section = [](const Program& program, std::uint32_t opcode) -> const Section* {
    const auto found = std::ranges::find_if(program.sections, [&](const Section& section) { return program.instructions[section.first].opcode == opcode; });
    return (found == program.sections.end() ? nullptr : &*found);
  };
  const Section* control_point_phase = (supported ? find_section(hull, dxbc::HS_CONTROL_POINT_PHASE_OPCODE) : nullptr);
  const Section* join_phase = (supported ? find_section(hull, dxbc::HS_JOIN_PHASE_OPCODE) : nullptr);
  // A hull shader without a control point phase passes its inputs through unchanged. No game shader does this, so it is
  // not supported.
  supported = supported && domain.position_register != NO_REGISTER && control_point_phase != nullptr && vertex.sections.size() == 1u && domain.sections.size() == 1u;

  // A register as tracked by the slice: its kind and index.
  enum class Kind : std::uint32_t { TEMP,
                                    INDEXABLE_TEMP,
                                    INPUT,
                                    CONTROL_POINT_OUTPUT,
                                    PATCH_CONSTANT_INPUT,
                                    OUTPUT,
                                    NONE };
  auto register_key = [](Kind kind, std::uint32_t index) { return (static_cast<std::uint32_t>(kind) << 16u) | (index & 0xFFFFu); };
  auto kind_of = [](std::uint32_t operand_type) {
    switch (operand_type) {
      case dxbc::TEMP_OPERAND:
        return Kind::TEMP;
      case dxbc::INDEXABLE_TEMP_OPERAND:
        return Kind::INDEXABLE_TEMP;
      case dxbc::INPUT_OPERAND:
      case dxbc::INPUT_CONTROL_POINT_OPERAND:
        return Kind::INPUT;
      case dxbc::OUTPUT_CONTROL_POINT_OPERAND:
        return Kind::CONTROL_POINT_OUTPUT;
      case dxbc::INPUT_PATCH_CONSTANT_OPERAND:
        return Kind::PATCH_CONSTANT_INPUT;
      case dxbc::OUTPUT_OPERAND:
        return Kind::OUTPUT;
      default:
        return Kind::NONE;
    }
  };
  // Finds the registers that a section's body needs to produce the seed registers. It adds every instruction that
  // writes a needed register and all control flow, along with the registers they read, until nothing changes. A write
  // is not assumed to overwrite earlier values, so the slice contains every instruction that can matter.
  auto slice = [&](const Program& program, const Section& section, std::unordered_set<std::uint32_t> needed) {
    struct Access {
      std::vector<std::uint32_t> reads;
      std::vector<std::uint32_t> writes;
    };
    std::vector<Access> accesses;
    for (std::size_t i = section.body; i + 1u < section.end; ++i) {
      const Instruction& instruction = program.instructions[i];
      const std::span<const std::uint32_t> code = program.code.subspan(instruction.start, instruction.length);
      Access& access = accesses.emplace_back();
      std::size_t operand_number = 0u;
      for (std::size_t t = dxbc::SkipExtended(code, 0u); t < code.size(); ++operand_number) {
        const std::size_t operand = t;
        const bool destination = operand_number < destinations(instruction.opcode);
        t += dxbc::WalkOperand(code, operand, [&](std::size_t position, std::uint32_t index, std::size_t immediate) {
          const std::uint32_t operand_type = dxbc::OperandType(code, position);
          const Kind kind = kind_of(operand_type);
          const std::uint32_t dimension = (code[position] >> 20u) & 3u;
          const bool register_index = (kind == Kind::INDEXABLE_TEMP ? index == 0u : index + 1u == dimension);
          if (kind == Kind::NONE || !register_index) return;
          if (immediate == SIZE_MAX) {
            // The register is selected at run time. Only temp arrays may be indexed this way.
            supported = false;
            return;
          }
          const std::uint32_t key = register_key(kind, code[immediate]);
          if (destination && position == operand) {
            access.writes.push_back(key);
          } else {
            access.reads.push_back(key);
          }
        });
      }
      // Control flow decides which writes run, so treat it as always needed.
      if (destinations(instruction.opcode) == 0u) {
        access.writes.push_back(register_key(Kind::NONE, 0u));
        needed.insert(register_key(Kind::NONE, 0u));
      }
    }
    for (bool added = true; added;) {
      added = false;
      for (const Access& access : accesses) {
        if (std::ranges::none_of(access.writes, [&](std::uint32_t key) { return needed.contains(key); })) continue;
        for (std::uint32_t key : access.reads) {
          added = needed.insert(key).second || added;
        }
      }
    }
    return needed;
  };
  auto registers_of = [](const std::unordered_set<std::uint32_t>& needed, Kind kind) {
    std::bitset<dxbc::INTERFACE_REGISTERS> registers;
    for (std::uint32_t key : needed) {
      if ((key >> 16u) == static_cast<std::uint32_t>(kind) && (key & 0xFFFFu) < dxbc::INTERFACE_REGISTERS) {
        registers.set(key & 0xFFFFu);
      }
    }
    return registers;
  };
  auto seeds_of = [&](const std::bitset<dxbc::INTERFACE_REGISTERS>& outputs) {
    std::unordered_set<std::uint32_t> seeds;
    for (std::uint32_t index = 0u; index < dxbc::INTERFACE_REGISTERS; ++index) {
      if (outputs.test(index)) {
        seeds.insert(register_key(Kind::OUTPUT, index));
      }
    }
    return seeds;
  };
  // Trace back from the domain shader's position: first its control points and patch constants, then the hull shader's
  // join phase and control point phase, then the vertex shader's outputs and inputs.
  std::bitset<dxbc::INTERFACE_REGISTERS> domain_inputs;
  std::bitset<dxbc::INTERFACE_REGISTERS> patch_constants;
  std::bitset<dxbc::INTERFACE_REGISTERS> control_point_outputs;
  std::bitset<dxbc::INTERFACE_REGISTERS> hull_inputs;
  std::bitset<dxbc::INTERFACE_REGISTERS> vertex_inputs;
  if (supported) {
    const std::unordered_set<std::uint32_t> domain_needed = slice(domain, domain.sections[0], {register_key(Kind::OUTPUT, domain.position_register)});
    domain_inputs = registers_of(domain_needed, Kind::INPUT);
    patch_constants = registers_of(domain_needed, Kind::PATCH_CONSTANT_INPUT);
    control_point_outputs = domain_inputs;
    if (patch_constants.any()) {
      supported = join_phase != nullptr;
      if (supported) {
        const std::unordered_set<std::uint32_t> join_needed = slice(hull, *join_phase, seeds_of(patch_constants));
        control_point_outputs |= registers_of(join_needed, Kind::CONTROL_POINT_OUTPUT);
        hull_inputs = registers_of(join_needed, Kind::INPUT);
      }
    }
  }
  if (supported) {
    hull_inputs |= registers_of(slice(hull, *control_point_phase, seeds_of(control_point_outputs)), Kind::INPUT);
    vertex_inputs = registers_of(slice(vertex, vertex.sections[0], seeds_of(hull_inputs)), Kind::INPUT) & ~vertex.system_inputs;
  }

  // Assign last frame's copies of the registers that cross an interface to registers that no signature on either side
  // uses.
  using RegisterMap = std::array<std::uint32_t, dxbc::INTERFACE_REGISTERS>;
  auto allocate = [&](const std::bitset<dxbc::INTERFACE_REGISTERS>& registers, std::initializer_list<std::span<const std::uint32_t>> signatures, RegisterMap* map) {
    map->fill(NO_REGISTER);
    std::uint32_t next = 0u;
    for (const std::span<const std::uint32_t> signature : signatures) {
      for (std::uint32_t e = 0u; signature.size() >= 4u && e < signature[2]; ++e) {
        next = std::max(next, signature[4u + e * 6u + 4u] + 1u);
      }
    }
    for (std::uint32_t index = 0u; index < dxbc::INTERFACE_REGISTERS; ++index) {
      if (!registers.test(index)) continue;
      if (next >= dxbc::INTERFACE_REGISTERS) {
        supported = false;
        return;
      }
      (*map)[index] = next++;
    }
  };
  RegisterMap vertex_input_map = {};
  RegisterMap vertex_output_map = {};
  RegisterMap control_point_map = {};
  RegisterMap patch_constant_map = {};
  allocate(vertex_inputs, {dxbc::FindChunk(vertex.tokens, dxbc::ISGN_FOURCC)}, &vertex_input_map);
  allocate(hull_inputs, {dxbc::FindChunk(vertex.tokens, dxbc::OSGN_FOURCC), dxbc::FindChunk(hull.tokens, dxbc::ISGN_FOURCC)}, &vertex_output_map);
  allocate(control_point_outputs, {dxbc::FindChunk(hull.tokens, dxbc::OSGN_FOURCC), dxbc::FindChunk(domain.tokens, dxbc::ISGN_FOURCC)}, &control_point_map);
  allocate(patch_constants, {dxbc::FindChunk(hull.tokens, dxbc::PCSG_FOURCC), dxbc::FindChunk(domain.tokens, dxbc::PCSG_FOURCC)}, &patch_constant_map);
  for (std::size_t stage = 0u; stage < programs.size(); ++stage) {
    pipeline.previous_slots[stage].fill(VelocityPipeline::NO_SLOT);
    std::size_t free_slot = 0u;
    for (std::size_t slot = 0u; slot < VERTEX_CONSTANT_SLOTS; ++slot) {
      if (!programs[stage].read_slots[slot]) continue;
      while (free_slot < VERTEX_CONSTANT_SLOTS && programs[stage].read_slots[free_slot]) {
        ++free_slot;
      }
      if (free_slot == VERTEX_CONSTANT_SLOTS) {
        supported = false;
        break;
      }
      pipeline.previous_slots[stage][slot] = static_cast<std::uint8_t>(free_slot++);
    }
  }

  // Register maps for each section: inputs, last frame's control point outputs (of a join phase), and patch constant
  // inputs and outputs. Unmapped registers keep their number in last frame's body, because nothing that is needed reads
  // them.
  struct Maps {
    const RegisterMap* inputs = nullptr;
    const RegisterMap* control_point_outputs = nullptr;
    const RegisterMap* patch_constants = nullptr;
    const RegisterMap* outputs = nullptr;
  };
  // How to rewrite an operand.
  // - For last frame's body: temps move, registers are mapped, constant buffers use last frame's slots, and unneeded
  //   outputs go to an unused temp.
  // - For the domain shader's current-frame body: every output except the position goes to the unused temp.
  struct Rewrite {
    bool previous = false;
    std::uint32_t temp_offset = 0u;
    std::uint32_t indexable_offset = 0u;
    std::uint32_t unused_temp = 0u;
    std::uint32_t position_output = 0u;
    Maps maps;
    const std::array<std::uint8_t, VERTEX_CONSTANT_SLOTS>* slots = nullptr;
  };
  auto rewrite_operand = [&](std::vector<std::uint32_t>* code, std::size_t operand, bool domain_stage, const Rewrite& rewrite) {
    return dxbc::WalkOperand(*code, operand, [&](std::size_t position, std::uint32_t index, std::size_t immediate) {
      const std::uint32_t dimension = ((*code)[position] >> 20u) & 3u;
      const Kind kind = kind_of(dxbc::OperandType(*code, position));
      const bool register_index = (kind == Kind::INDEXABLE_TEMP ? index == 0u : index + 1u == dimension);
      auto map_register = [&](const RegisterMap* map) {
        if (rewrite.previous && map != nullptr && immediate != SIZE_MAX && (*code)[immediate] < dxbc::INTERFACE_REGISTERS && (*map)[(*code)[immediate]] != NO_REGISTER) {
          (*code)[immediate] = (*map)[(*code)[immediate]];
        }
      };
      // Redirect an unneeded output (in the domain shader, any output except the position) to the unused temp.
      auto to_unused_temp = [&]() {
        if (immediate == SIZE_MAX || dimension != 1u) {
          supported = false;
          return;
        }
        (*code)[position] &= ~(0xFFu << 12u);
        (*code)[immediate] = rewrite.unused_temp;
      };
      if (dxbc::OperandType(*code, position) == dxbc::CONSTANT_BUFFER_OPERAND) {
        if (rewrite.previous && index == 0u && immediate != SIZE_MAX && (*code)[immediate] < VERTEX_CONSTANT_SLOTS) {
          (*code)[immediate] = (*rewrite.slots)[(*code)[immediate]];
        }
        return;
      }
      if (!register_index) return;
      switch (kind) {
        case Kind::TEMP:
          if (rewrite.previous && immediate != SIZE_MAX) {
            (*code)[immediate] += rewrite.temp_offset;
          }
          break;
        case Kind::INDEXABLE_TEMP:
          if (rewrite.previous && immediate != SIZE_MAX) {
            (*code)[immediate] += rewrite.indexable_offset;
          }
          break;
        case Kind::INPUT:
          map_register(rewrite.maps.inputs);
          break;
        case Kind::CONTROL_POINT_OUTPUT:
          map_register(rewrite.maps.control_point_outputs);
          break;
        case Kind::PATCH_CONSTANT_INPUT:
          map_register(rewrite.maps.patch_constants);
          break;
        case Kind::OUTPUT:
          if (domain_stage) {
            if (immediate != SIZE_MAX && (*code)[immediate] == domain.position_register) {
              (*code)[immediate] = rewrite.position_output;
            } else {
              to_unused_temp();
            }
          } else if (rewrite.previous) {
            if (immediate != SIZE_MAX && (*code)[immediate] < dxbc::INTERFACE_REGISTERS && (*rewrite.maps.outputs)[(*code)[immediate]] != NO_REGISTER) {
              (*code)[immediate] = (*rewrite.maps.outputs)[(*code)[immediate]];
            } else {
              to_unused_temp();
            }
          }
          break;
        default:
          break;
      }
    });
  };

  // Returns a signature with a copy of each element whose register the map moves. The copy has the prefix added to its
  // name, uses the mapped register and has no system value.
  auto previous_signature = [&](std::span<const std::uint32_t> chunk, const RegisterMap& map) {
    constexpr std::size_t ELEMENT_TOKENS = 6u;
    // Element and string offsets are relative to the chunk's data, after its fourcc and size.
    const std::span<const std::uint32_t> data = chunk.subspan(2u);
    const auto* data_bytes = reinterpret_cast<const char*>(data.data());
    struct Element {
      std::string name;
      std::array<std::uint32_t, ELEMENT_TOKENS> tokens;
    };
    std::vector<Element> elements;
    for (std::uint32_t e = 0u; e < data[0]; ++e) {
      Element& element = elements.emplace_back();
      std::copy_n(data.begin() + 2 + static_cast<std::ptrdiff_t>(e * ELEMENT_TOKENS), ELEMENT_TOKENS, element.tokens.begin());
      element.name = data_bytes + element.tokens[0];
    }
    for (std::size_t e = 0u, count = elements.size(); e < count; ++e) {
      const std::uint32_t index = elements[e].tokens[4];
      if (index >= dxbc::INTERFACE_REGISTERS || map[index] == NO_REGISTER) continue;
      Element copy = elements[e];
      copy.name = std::string(VELOCITY_SEMANTIC_PREFIX) + copy.name;
      copy.tokens[2] = 0u;
      copy.tokens[4] = map[index];
      elements.push_back(std::move(copy));
    }
    std::vector<std::uint32_t> signature = {chunk[0], 0u, static_cast<std::uint32_t>(elements.size()), 8u};
    std::string strings;
    const std::size_t strings_offset = 8u + elements.size() * ELEMENT_TOKENS * sizeof(std::uint32_t);
    for (Element& element : elements) {
      element.tokens[0] = static_cast<std::uint32_t>(strings_offset + strings.size());
      strings += element.name;
      strings.push_back('\0');
      signature.insert(signature.end(), element.tokens.begin(), element.tokens.end());
    }
    strings.resize((strings.size() + 3u) & ~std::size_t{3u}, '\0');
    const std::size_t strings_start = signature.size();
    signature.resize(strings_start + strings.size() / sizeof(std::uint32_t));
    std::memcpy(signature.data() + strings_start, strings.data(), strings.size());
    signature[1] = static_cast<std::uint32_t>((signature.size() - 2u) * sizeof(std::uint32_t));
    return signature;
  };

  // Builds the copy of a program. For each section it emits the declarations, with those for last frame's registers
  // added after the last of their kind, then the original body (outputs redirected in the domain shader), then last
  // frame's body.
  auto build = [&](std::size_t stage, const std::array<Maps, 3>& section_maps, const std::array<RegisterMap, 3>& signature_maps) {
    const Program& program = programs[stage];
    const bool domain_stage = stage == 2u;
    std::vector<std::uint32_t> emitted = {program.code[2], 0u};
    auto emit = [&](std::span<const std::uint32_t> code) { emitted.insert(emitted.end(), code.begin(), code.end()); };
    auto tokens_of = [&](const Instruction& instruction) {
      const std::span<const std::uint32_t> code = program.code.subspan(instruction.start, instruction.length);
      return std::vector<std::uint32_t>(code.begin(), code.end());
    };
    for (std::size_t s = 0u; s < program.sections.size(); ++s) {
      const Section& section = program.sections[s];
      const std::uint32_t first_opcode = program.instructions[section.first].opcode;
      // Select the section's maps: the hull shader's control point phase, its join phase, or the whole program.
      std::size_t map_index = 0u;
      if (first_opcode == dxbc::HS_JOIN_PHASE_OPCODE) {
        map_index = 2u;
      } else if (first_opcode == dxbc::HS_CONTROL_POINT_PHASE_OPCODE) {
        map_index = 1u;
      }
      const Maps& maps = section_maps[map_index];
      // Leave a join phase unchanged when last frame's position needs none of its patch constants.
      const bool copies_body = section.body < section.end && !(first_opcode == dxbc::HS_JOIN_PHASE_OPCODE && patch_constants.none());
      std::uint32_t temps = 0u;
      bool declares_temps = false;
      std::uint32_t indexable_temps = 0u;
      for (std::size_t i = section.first; i < section.body; ++i) {
        const Instruction& instruction = program.instructions[i];
        if (instruction.opcode == dxbc::DCL_TEMPS_OPCODE) {
          temps = program.code[instruction.start + 1u];
          declares_temps = true;
        } else if (instruction.opcode == dxbc::DCL_INDEXABLE_TEMP_OPCODE) {
          indexable_temps = std::max(indexable_temps, program.code[instruction.start + 1u] + 1u);
        }
      }
      const Rewrite previous = {.previous = true, .temp_offset = temps, .indexable_offset = indexable_temps, .unused_temp = 2u * temps, .position_output = 2u, .maps = maps, .slots = &pipeline.previous_slots[stage]};
      // Returns a declaration's copy for last frame's registers, or nothing when it declares none of them.
      auto previous_declaration = [&](const Instruction& instruction) -> std::vector<std::uint32_t> {
        std::vector<std::uint32_t> code = tokens_of(instruction);
        switch (instruction.opcode) {
          case dxbc::DCL_CONSTANT_BUFFER_OPCODE:
            code[2] = pipeline.previous_slots[stage][code[2]];
            return code;
          case dxbc::DCL_INDEXABLE_TEMP_OPCODE:
            code[1] += indexable_temps;
            return code;
          case dxbc::DCL_INPUT_OPCODE:
          case dxbc::DCL_INPUT_SIV_OPCODE:
          case dxbc::DCL_OUTPUT_OPCODE:
          case dxbc::DCL_OUTPUT_SIV_OPCODE:
          case dxbc::DCL_INDEX_RANGE_OPCODE:
            break;
          default:
            return {};
        }
        const Kind kind = kind_of(dxbc::OperandType(code, 1u));
        const RegisterMap* map = nullptr;
        switch (kind) {
          case Kind::INPUT:
            map = maps.inputs;
            break;
          case Kind::CONTROL_POINT_OUTPUT:
            map = maps.control_point_outputs;
            break;
          case Kind::PATCH_CONSTANT_INPUT:
            map = maps.patch_constants;
            break;
          case Kind::OUTPUT:
            map = (domain_stage ? nullptr : maps.outputs);
            break;
          default:
            break;
        }
        std::uint32_t declared = NO_REGISTER;
        dxbc::WalkOperand(code, 1u, [&](std::size_t position, std::uint32_t index, std::size_t immediate) {
          if (position == 1u && index + 1u == ((code[1] >> 20u) & 3u) && immediate != SIZE_MAX) {
            declared = code[immediate];
          }
        });
        if (map == nullptr || declared >= dxbc::INTERFACE_REGISTERS || (*map)[declared] == NO_REGISTER) return {};
        // A register range would have to move as a whole, which is not supported.
        if (instruction.opcode == dxbc::DCL_INDEX_RANGE_OPCODE) {
          supported = false;
          return {};
        }
        const std::size_t operand_length = rewrite_operand(&code, 1u, false, previous);
        // The copy of a system value is a plain input or output.
        const std::uint32_t plain = (instruction.opcode <= dxbc::DCL_INPUT_SIV_OPCODE ? dxbc::DCL_INPUT_OPCODE : dxbc::DCL_OUTPUT_OPCODE);
        code.resize(1u + operand_length);
        code[0] = (code[0] & ~(0x7FFu | (0x7Fu << 24u))) | plain | (static_cast<std::uint32_t>(code.size()) << 24u);
        return code;
      };
      // Find the last declaration of each kind. Last frame's copies of that kind go after it.
      auto kind_of_declaration = [](std::uint32_t opcode) -> int {
        if (opcode == dxbc::DCL_CONSTANT_BUFFER_OPCODE) return 0;
        if (opcode == dxbc::DCL_INDEXABLE_TEMP_OPCODE) return 1;
        if (opcode >= dxbc::DCL_INPUT_OPCODE && opcode <= dxbc::DCL_INPUT_SIV_OPCODE) return 2;
        if (opcode >= dxbc::DCL_OUTPUT_OPCODE && opcode <= dxbc::DCL_OUTPUT_SIV_OPCODE) return 3;
        if (opcode == dxbc::DCL_INDEX_RANGE_OPCODE) return 4;
        return -1;
      };
      std::array<std::size_t, 5> last_of_kind;
      last_of_kind.fill(SIZE_MAX);
      for (std::size_t i = section.first; i < section.body; ++i) {
        if (const int kind = kind_of_declaration(program.instructions[i].opcode); kind >= 0) {
          last_of_kind[static_cast<std::size_t>(kind)] = i;
        }
      }
      if (copies_body && domain_stage && !declares_temps) {
        supported = false;
      }
      for (std::size_t i = section.first; i < section.body; ++i) {
        const Instruction& instruction = program.instructions[i];
        const int kind = kind_of_declaration(instruction.opcode);
        if (instruction.opcode == dxbc::DCL_TEMPS_OPCODE && copies_body) {
          // Declares the original temps, last frame's temps and the unused one.
          emit(std::array<std::uint32_t, 2>{program.code[instruction.start], 2u * temps + 1u});
        } else if (domain_stage && kind == 3) {
          // dcl_output_siv o0.xyzw, position; dcl_output o1.xyzw; dcl_output o2.xyzw.
          if (i == last_of_kind[3]) {
            emit(std::array<std::uint32_t, 10>{0x04000067u, 0x001020F2u, 0u, dxbc::POSITION_VALUE, 0x03000065u, 0x001020F2u, 1u, 0x03000065u, 0x001020F2u, 2u});
          }
        } else {
          emit(tokens_of(instruction));
        }
        if (kind < 0 || i != last_of_kind[static_cast<std::size_t>(kind)] || (!copies_body && kind != 0)) continue;
        for (std::size_t j = section.first; j <= i; ++j) {
          if (kind_of_declaration(program.instructions[j].opcode) == kind) {
            emit(previous_declaration(program.instructions[j]));
          }
        }
      }
      if (section.body == section.end) continue;
      const auto body = std::span(program.instructions).subspan(section.body, section.end - section.body - 1u);
      for (const Instruction& instruction : body) {
        if (!domain_stage) {
          emit(tokens_of(instruction));
          continue;
        }
        std::vector<std::uint32_t> current = tokens_of(instruction);
        const std::size_t first_operand = dxbc::SkipExtended(current, 0u);
        const bool writes_position = destinations(instruction.opcode) > 0u && dxbc::OperandType(current, first_operand) == dxbc::OUTPUT_OPERAND
                                     && current[dxbc::SkipExtended(current, first_operand)] == domain.position_register;
        for (std::size_t t = first_operand; t < current.size();) {
          t += rewrite_operand(&current, t, true, {.unused_temp = 2u * temps, .position_output = 0u});
        }
        emit(current);
        if (writes_position) {
          // Emit the same value as this frame's clip position. An instruction with two destinations would write its
          // other one twice, so it is not supported.
          supported = supported && destinations(instruction.opcode) == 1u;
          std::vector<std::uint32_t> clip = tokens_of(instruction);
          for (std::size_t t = first_operand; t < clip.size();) {
            t += rewrite_operand(&clip, t, true, {.unused_temp = 2u * temps, .position_output = 1u});
          }
          emit(clip);
        }
      }
      if (copies_body) {
        for (const Instruction& instruction : body) {
          std::vector<std::uint32_t> code = tokens_of(instruction);
          for (std::size_t t = dxbc::SkipExtended(code, 0u); t < code.size();) {
            t += rewrite_operand(&code, t, domain_stage, previous);
          }
          emit(code);
        }
      }
      emit(tokens_of(program.instructions[section.end - 1u]));
    }
    emitted[1] = static_cast<std::uint32_t>(emitted.size());
    std::vector<std::uint32_t> program_chunk = {program.code[0], static_cast<std::uint32_t>(emitted.size() * sizeof(std::uint32_t))};
    program_chunk.insert(program_chunk.end(), emitted.begin(), emitted.end());
    std::vector<std::vector<std::uint32_t>> rebuilt;
    // The chunks below point into this vector, so it must not reallocate.
    rebuilt.reserve(program.tokens[7]);
    std::vector<std::span<const std::uint32_t>> chunks;
    for (std::uint32_t chunk = 0u; chunk < program.tokens[7]; ++chunk) {
      const std::size_t start = program.tokens[8u + chunk] / sizeof(std::uint32_t);
      const std::span<const std::uint32_t> game_chunk = program.tokens.subspan(start, 2u + program.tokens[start + 1u] / sizeof(std::uint32_t));
      switch (game_chunk[0]) {
        case dxbc::SHEX_FOURCC:
        case dxbc::SHDR_FOURCC:
          chunks.emplace_back(program_chunk);
          break;
        case dxbc::ISGN_FOURCC:
          chunks.emplace_back(rebuilt.emplace_back(previous_signature(game_chunk, signature_maps[0])));
          break;
        case dxbc::OSGN_FOURCC:
          if (domain_stage) {
            // Use the motion vertex shader's output signature: SV_Position, this frame's clip position and last
            // frame's.
            chunks.push_back(dxbc::FindChunk(std::span(reinterpret_cast<const std::uint32_t*>(__upscaling_motion_vertex.data()), __upscaling_motion_vertex.size() / sizeof(std::uint32_t)),
                                             dxbc::OSGN_FOURCC));
          } else {
            chunks.emplace_back(rebuilt.emplace_back(previous_signature(game_chunk, signature_maps[1])));
          }
          break;
        case dxbc::PCSG_FOURCC:
          chunks.emplace_back(rebuilt.emplace_back(previous_signature(game_chunk, signature_maps[2])));
          break;
        default:
          chunks.push_back(game_chunk);
          break;
      }
    }
    return dxbc::BuildContainer(chunks);
  };
  std::array<std::vector<std::uint8_t>, 3> velocity_codes;
  if (supported) {
    const RegisterMap none = [] {
      RegisterMap map = {};
      map.fill(UINT32_MAX);
      return map;
    }();
    velocity_codes[0] = build(0u, {Maps{.inputs = &vertex_input_map, .outputs = &vertex_output_map}, Maps{}, Maps{}}, {vertex_input_map, vertex_output_map, none});
    velocity_codes[1] = build(1u, {Maps{}, Maps{.inputs = &vertex_output_map, .outputs = &control_point_map}, Maps{.inputs = &vertex_output_map, .control_point_outputs = &control_point_map, .outputs = &patch_constant_map}},
                              {vertex_output_map, control_point_map, patch_constant_map});
    velocity_codes[2] = build(2u, {Maps{.inputs = &control_point_map, .patch_constants = &patch_constant_map}, Maps{}, Maps{}}, {control_point_map, none, patch_constant_map});
  }
  if (supported) {
    ID3D11Device* device = nullptr;
    context->GetDevice(&device);
    const std::array<HRESULT, 3> results = {
        device->CreateVertexShader(velocity_codes[0].data(), velocity_codes[0].size(), nullptr, &pipeline.vertex_shader),
        device->CreateHullShader(velocity_codes[1].data(), velocity_codes[1].size(), nullptr, &pipeline.hull_shader),
        device->CreateDomainShader(velocity_codes[2].data(), velocity_codes[2].size(), nullptr, &pipeline.domain_shader),
    };
    device->Release();
    for (HRESULT result : results) {
      if (FAILED(result)) {
        WarnOnce("cannot create a velocity copy of a tessellated draw's shaders; its draws keep the camera's motion", result);
      }
    }
    pipeline.vertex_code = std::move(velocity_codes[0]);
  }
#ifndef NDEBUG
  if (!supported) {
    reshade::log::message(reshade::log::level::info,
                          std::format("batmanac velocity copies: VS 0x{:08X} HS 0x{:08X} DS 0x{:08X} do not fit; their draws keep the camera's motion", vertex_shader,
                                      hull_shader_hash, domain_shader_hash)
                              .c_str());
  }
#endif
  return &pipeline;
}

}  // namespace batmanac::upscaling
