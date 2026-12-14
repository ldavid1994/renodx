/*
 * Copyright (C) 2026 boostedwarr
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <array>
#include <cctype>
#include <cstdint>
#include <format>
#include <map>
#include <regex>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

// Lifts PhysXCore's 32-bit PTX modules (.address_size 32, sm_52) to 64-bit addressing in one D3D12 buffer that mirrors
// PhysX's device memory: every global address becomes base_delta + zext(ptr32), with base_delta an appended .u64 entry
// parameter, so the kernels' own 32-bit pointer arithmetic is unchanged. Shared and local addresses stay 32-bit.
//  - ld/st/atom/red .global and generic: the address register or immediate is zero-extended and moved by base_delta.
//  - .const symbols live in the mirror at their 32-bit device address: ld.const becomes ld.global there, and mov.u32
//    of a symbol becomes its address.
//  - cvta.to.global.u32 is the identity on a 32-bit global address and becomes mov.b32. A cvta to or from a shared or
//    local address is a lift error: generic accesses are lifted as global ones.
//  - tex.1d on a texture reference reads the mirror through its TextureSlot {address, count, channels, 0} at a fixed
//    64-bit GPU address; an index outside [0, count) reads zeros.
//  - .func definitions and declarations are dropped: the modules make no calls.
namespace batmanac::physx_bridge {

struct LiftInputs {
  // .const symbol name -> 32-bit device address.
  std::map<std::string, std::uint32_t> symbols;
  // Texture reference name -> GPU virtual address of its TextureSlot.
  std::map<std::string, std::uint64_t> texture_slots;
  // Texture fetches read through the coherent cache path (ld.global) instead of the read-only one (ld.global.nc).
  bool coherent_texture_loads = false;
};

struct LiftResult {
  std::string ptx;
  std::vector<std::string> entries;
  // The entries that read a texture reference.
  std::vector<std::string> texture_entries;
  std::vector<std::string> errors;
};

[[nodiscard]] static LiftResult LiftPtx(std::string_view source, const LiftInputs& inputs) {
  static const std::regex MEMORY(R"(^(\s*)(@!?%\w+\s+)?(ld|st|atom|red|ldu)((?:\.[a-z0-9_]+)*)(\s+)([^\[]*)\[([^\]]+)\](.*)$)");
  static const std::regex CVTA(R"(^(\s*)(@!?%\w+\s+)?cvta\.to\.global\.u32\s+(%\w+),\s*(%\w+);(.*)$)");
  static const std::regex CVTA_SHARED_OR_LOCAL(R"(\bcvta\.(?:to\.)?(?:shared|local)\b)");
  static const std::regex MOV_SYMBOL(R"(^(\s*)(@!?%\w+\s+)?mov\.u32\s+(%\w+),\s*(\w+)(?:\+(-?\d+))?;(.*)$)");
  static const std::regex TEX(
      R"(^(\s*)(@(!?)(%\w+)\s+)?tex\.1d\.v4\.(f32|u32|s32)\.s32\s+\{\s*(%\w+),\s*(%\w+),\s*(%\w+),\s*(%\w+)\s*\},\s*\[(\w+),\s*\{\s*(%\w+)\s*\}\];(.*)$)");
  static const std::regex ADDRESS(R"(^\s*(%?\w+)\s*(?:\+\s*(-?\d+))?\s*$)");
  static const std::regex ENTRY(R"(^\s*(?:\.visible\s+)?\.entry\s+(\w+)\s*\()");
  static const std::regex FUNC(R"(^\s*\.(?:weak|visible|extern)?\s*\.?func\b)");

  LiftResult result;
  std::string out;
  out.reserve(source.size() * 2u);
  enum class State : std::uint8_t { TOP, ENTRY_PARAMETERS, ENTRY_OPEN, BODY, FUNC };
  State state = State::TOP;
  int depth = 0;
  bool func_opened = false;
  bool entry_has_parameters = false;
  std::uint32_t label = 0u;
  // Tracks braces of a dropped .func; it ends at its closing brace, or at its ';' when it is a declaration.
  auto skip_func_line = [&](const std::string& line) {
    for (const char c : line) {
      if (c == '{') {
        ++depth;
        func_opened = true;
      } else if (c == '}') {
        --depth;
      }
    }
    if ((func_opened && depth == 0) || (!func_opened && line.find(';') != std::string::npos)) {
      state = State::TOP;
    }
  };
  // A 32-bit address operand (register, symbol or immediate) zero-extended into %pxa and moved by base_delta; the
  // returned operand keeps the original offset.
  auto global_address = [&](const std::string& operand, std::string* prefix) -> std::string {
    std::smatch match;
    if (!std::regex_match(operand, match, ADDRESS)) {
      result.errors.push_back(std::format("address form [{}]", operand));
      return operand;
    }
    const std::string base = match[1];
    const std::string offset = (match[2].matched ? std::string(match[2]) : std::string());
    if (base.starts_with("%")) {
      *prefix += std::format("cvt.u64.u32 %pxa, {};\nadd.s64 %pxa, %pxa, %pxd;\n", base);
    } else if (const auto symbol = inputs.symbols.find(base); symbol != inputs.symbols.end()) {
      *prefix += std::format("mov.u64 %pxa, {};\nadd.s64 %pxa, %pxa, %pxd;\n", symbol->second);
    } else if (std::isdigit(static_cast<unsigned char>(base[0])) != 0) {
      *prefix += std::format("mov.u64 %pxa, {};\nadd.s64 %pxa, %pxa, %pxd;\n", base);
    } else {
      result.errors.push_back(std::format("address base [{}]", operand));
      return operand;
    }
    if (offset.empty() || offset == "0") return "%pxa";
    return "%pxa+" + offset;
  };

  std::istringstream lines{std::string(source)};
  for (std::string line; std::getline(lines, line);) {
    if (!line.empty() && line.back() == '\r') {
      line.pop_back();
    }
    std::smatch match;
    switch (state) {
      case State::FUNC:
        skip_func_line(line);
        continue;
      case State::TOP:
        if (line.starts_with(".address_size 32")) {
          out += ".address_size 64\n";
        } else if (std::regex_search(line, FUNC)) {
          state = State::FUNC;
          depth = 0;
          func_opened = false;
          skip_func_line(line);
        } else if (line.starts_with(".global .texref ") || line.starts_with(".const ")) {
          // No-op: texture references and constant symbols are dropped; the mirror holds their data.
        } else if (std::regex_search(line, match, ENTRY)) {
          result.entries.push_back(match[1]);
          if (line.find(')') != std::string::npos) {
            result.errors.push_back(std::format("one-line entry header: {}", line));
          }
          out += line + "\n";
          state = State::ENTRY_PARAMETERS;
          entry_has_parameters = false;
        } else {
          out += line + "\n";
        }
        continue;
      case State::ENTRY_PARAMETERS:
        if (const auto first = line.find_first_not_of(" \t"); first != std::string::npos && line.substr(first) == ")") {
          if (entry_has_parameters) {
            out.pop_back();
            out += ",\n";
          }
          out += ".param .u64 _physx_base_delta\n)\n";
          state = State::ENTRY_OPEN;
        } else {
          entry_has_parameters = entry_has_parameters || line.find(".param") != std::string::npos;
          out += line + "\n";
        }
        continue;
      case State::ENTRY_OPEN:
        out += line + "\n";
        if (line.find('{') != std::string::npos) {
          out += ".reg .b64 %pxd;\n.reg .b64 %pxa;\n.reg .b32 %pxt<4>;\n.reg .pred %pxp<3>;\nld.param.u64 %pxd, [_physx_base_delta];\n";
          state = State::BODY;
          depth = 1;
        }
        continue;
      case State::BODY:
        break;
    }

    for (const char c : line) {
      if (c == '{') {
        ++depth;
      }
      if (c == '}') {
        --depth;
      }
    }
    if (depth == 0) {
      out += line + "\n";
      state = State::TOP;
      continue;
    }
    if (const std::string_view code = std::string_view(line).substr(0u, line.find("//")); std::regex_search(code.begin(), code.end(), CVTA_SHARED_OR_LOCAL)) {
      result.errors.push_back(std::format("shared or local cvta: {}", line));
      continue;
    }
    if (std::regex_match(line, match, TEX)) {
      const std::string texture = match[10];
      const std::string coordinate = match[11];
      const std::array<std::string, 4> outputs = {match[6], match[7], match[8], match[9]};
      const auto slot = inputs.texture_slots.find(texture);
      if (slot == inputs.texture_slots.end()) {
        result.errors.push_back(std::format("texture reference without a slot: {}", texture));
        continue;
      }
      if (result.texture_entries.empty() || result.texture_entries.back() != result.entries.back()) {
        result.texture_entries.push_back(result.entries.back());
      }
      const std::string skip = std::format("$px_tex_{}", label++);
      const bool guarded = match[2].matched;
      if (guarded) {
        out += std::format("@{}{} bra {};\n", (match[3] == "!" ? "" : "!"), std::string(match[4]), skip);
      }
      out += std::format("mov.u64 %pxa, {};\n", slot->second);
      out += "ld.global.v4.u32 {%pxt0, %pxt1, %pxt2, %pxt3}, [%pxa];\n";
      out += std::format("setp.lt.u32 %pxp0, {}, %pxt1;\n", coordinate);
      out += "shl.b32 %pxt3, %pxt2, 2;\n";
      out += std::format("mad.lo.u32 %pxt3, {}, %pxt3, %pxt0;\n", coordinate);
      out += "cvt.u64.u32 %pxa, %pxt3;\nadd.s64 %pxa, %pxa, %pxd;\n";
      out += "setp.eq.u32 %pxp1, %pxt2, 4;\nand.pred %pxp1, %pxp1, %pxp0;\nsetp.eq.u32 %pxp2, %pxt2, 1;\nand.pred %pxp2, %pxp2, %pxp0;\n";
      for (const std::string& output : outputs) {
        out += std::format("mov.b32 {}, 0;\n", output);
      }
      const std::string_view load = (inputs.coherent_texture_loads ? "ld.global" : "ld.global.nc");
      out += std::format("@%pxp1 {}.v4.b32 {{{}, {}, {}, {}}}, [%pxa];\n", load, outputs[0], outputs[1], outputs[2], outputs[3]);
      out += std::format("@%pxp2 {}.b32 {}, [%pxa];\n", load, outputs[0]);
      if (guarded) {
        out += skip + ":\n";
      }
      continue;
    }
    if (std::regex_match(line, match, CVTA)) {
      out += std::format("{}{}mov.b32 {}, {};{}\n", std::string(match[1]), std::string(match[2]), std::string(match[3]), std::string(match[4]), std::string(match[5]));
      continue;
    }
    if (std::regex_match(line, match, MOV_SYMBOL)) {
      if (const auto symbol = inputs.symbols.find(match[4]); symbol != inputs.symbols.end()) {
        const std::int64_t offset = (match[5].matched ? std::stoll(match[5]) : 0);
        out += std::format("{}{}mov.u32 {}, {};{}\n", std::string(match[1]), std::string(match[2]), std::string(match[3]), symbol->second + offset, std::string(match[6]));
        continue;
      }
    }
    if (std::regex_match(line, match, MEMORY)) {
      std::string modifiers = match[4];
      auto has = [&](std::string_view space) { return modifiers.find(std::format(".{}", space)) != std::string::npos; };
      if (has("shared") || has("local") || has("param")) {
        out += line + "\n";
        continue;
      }
      if (has("const")) {
        modifiers.replace(modifiers.find(".const"), 6, ".global");
      }
      std::string prefix;
      const std::string address = global_address(match[7], &prefix);
      out += std::format("{}{}{}{}{}{}{}[{}]{}\n", prefix, std::string(match[1]), std::string(match[2]), std::string(match[3]), modifiers, std::string(match[5]), std::string(match[6]),
                         address, std::string(match[8]));
      continue;
    }
    out += line + "\n";
  }
  if (state != State::TOP) {
    result.errors.push_back("the module ends inside an entry or function");
  }
  for (const auto& [name, address] : inputs.symbols) {
    if (std::regex_search(out, std::regex(std::format("[^\\w]{}[^\\w]", name)))) {
      result.errors.push_back(std::format("symbol left: {}", name));
    }
  }
  result.ptx = std::move(out);
  return result;
}

}  // namespace batmanac::physx_bridge
