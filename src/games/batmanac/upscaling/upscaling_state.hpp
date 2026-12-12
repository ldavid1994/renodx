/*
 * Copyright (C) 2026 boostedwarr
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <d3d11.h>
#include <Windows.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bitset>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <format>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <ranges>
#include <shared_mutex>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <include/reshade.hpp>

#include "../../../utils/data.hpp"
#include "../shared.h"
#include "./engine_offsets.hpp"
#include "./upscaling_types.hpp"

// State the upscaling passes share: the views the game thread queues for the render thread and their pairing, each
// moving draw's captured data, the frame's motion batches and the settings.
namespace batmanac::upscaling {

static std::atomic<std::uint64_t> rendering_thread_starts = 0u;

// The exe's base address, read when the engine hooks are installed: the call sites below are offsets from it.
static std::uintptr_t game_image = 0u;
static InitViewsFunction init_views_trampoline = nullptr;

// The proxies in a view's post-process list (+0x16C0, count +0x16C4) that the post-process runner calls with depth
// priority group 1 and lighting only 0: [proxy + 4] holds the group in bits 0-2 and lighting only in bit 4.
[[nodiscard]] static std::uint32_t CountGroupOneEffectProxies(const void* view) {
  const auto* proxies = reinterpret_cast<const void*>(EngineField<std::uintptr_t>(view, VIEW_POST_PROCESS_PROXIES_FIELD));
  std::uint32_t count = 0u;
  for (std::int32_t k = 0; k < EngineField<std::int32_t>(view, VIEW_POST_PROCESS_PROXY_COUNT_FIELD); ++k) {
    const auto* proxy = reinterpret_cast<const void*>(EngineField<std::uintptr_t>(proxies, static_cast<std::size_t>(k) * 4u));
    const auto proxy_flags = EngineField<std::uint32_t>(proxy, POST_PROCESS_PROXY_FLAGS_FIELD);
    count += ((proxy_flags & 7u) == 1u && (proxy_flags & 0x10u) == 0u ? 1u : 0u);
  }
  return count;
}

// Set once the add-on issued the game's draw itself, with the game's bound state, so the draw event skips it.
static thread_local bool game_draw_issued = false;

static void IssueDraw(ID3D11DeviceContext* context, const DrawArguments& draw) {
  if (draw.indexed) {
    context->DrawIndexedInstanced(draw.count, draw.instance_count, draw.first, draw.base_vertex, draw.first_instance);
  } else {
    context->DrawInstanced(draw.count, draw.instance_count, draw.first, draw.first_instance);
  }
}

static void ReleaseCapturedConstants(CapturedConstants* captured) {
  for (ID3D11Buffer*& buffer : captured->positions) {
    if (buffer != nullptr) {
      buffer->Release();
    }
    buffer = nullptr;
  }
}

#ifndef NDEBUG
// FViewport::Draw's callers in BatmanAC.exe, by return address: the engine tick's draw, LoadMap's draws before and after
// the map loads, and the other viewport clients' redraw. A player render is counted by the FViewport::Draw call its
// renderer was built in; the three values after the callers stand for a caller not read, for no FViewport::Draw call and
// for FViewport::Draw not hooked.
constexpr std::uint8_t VIEWPORT_DRAW_CALLER_NOT_READ = VIEWPORT_DRAW_RETURN_OFFSETS.size();
constexpr std::uint8_t OUTSIDE_VIEWPORT_DRAW = VIEWPORT_DRAW_CALLER_NOT_READ + 1u;
constexpr std::uint8_t VIEWPORT_DRAW_NOT_HOOKED = OUTSIDE_VIEWPORT_DRAW + 1u;

static std::string ViewportDrawCallerName(std::uint8_t caller) {
  switch (caller) {
    case VIEWPORT_DRAW_CALLER_NOT_READ:
      return "a caller not read";
    case OUTSIDE_VIEWPORT_DRAW:
      return "outside FViewport::Draw";
    case VIEWPORT_DRAW_NOT_HOOKED:
      return "FViewport::Draw not hooked";
    default:
      return std::format("0x{:08X}", game_image + VIEWPORT_DRAW_RETURN_OFFSETS[caller]);
  }
}
#endif

struct ResolveState {
  // The composite's copy for soft particles (a render target), the debug view's output (HDR10, created only in builds with
  // the debug views), the color the listed effects add to the scene (a render target), and the device depth of the
  // nearest museum glass pane (a render target, 1 where none drew).
  std::array<ComputeTarget, 4> outputs = {};
  // The frame whose listed effects outputs[2] holds.
  std::uint64_t effect_color_frame = UINT64_MAX;
  // The frame whose glass depth outputs[3] holds.
  std::uint64_t glass_depth_frame = UINT64_MAX;
  // The scene alpha accumulated over the jittered frames, written back over the scene's alpha by the composite: each resolve
  // reads depth_history[history_index ^ 1] and writes depth_history[history_index].
  std::array<ComputeTarget, 2> depth_history = {};
  // The color input of each resolve, read and written like depth_history; created only in builds with the warp error
  // debug view.
  std::array<ComputeTarget, 2> color_history = {};
  std::uint32_t history_index = 0u;
  // The debug view needs an HDR10 back buffer; another format is logged once.
  bool debug_view_format_logged = false;
  // The player render count at the last Present: a debug view is shown once, at the first Present after its render.
  std::uint64_t presented_render = UINT64_MAX;
  // The last resolve handed the upscaler the motion without the camera's (a debug view).
  bool upscaler_got_tracked_motion = false;
  // Last frame whose composite also wrote outputs[0].
  std::uint64_t composite_output_frame = UINT64_MAX;
  std::uint32_t width = 0u;
  std::uint32_t height = 0u;
  reshade::api::pipeline_layout layout = {0};
  reshade::api::pipeline prepare_pipeline = {0};
  ID3D11VertexShader* composite_vertex_shader = nullptr;
  ID3D11PixelShader* composite_pixel_shader = nullptr;
  // The composite pixel shader's b0: [0] keeps the accumulated alpha in the particle snapshot, [1] takes group_one_scene's.
  std::array<ID3D11Buffer*, 2> composite_snapshot_alpha = {};
  // Depth priority group 1's scene depth and color, copied when the engine starts group 2 in a player render: groups 2-3
  // (x-ray, scan and thermal views) clear that depth and overwrite that alpha before the replay tests against and fades by them.
  ID3D11Texture2D* group_one_depth = nullptr;
  // Views of group_one_depth, by the Flags (read-only depth and stencil) of the recorded view each one replaces.
  std::array<ID3D11DepthStencilView*, 4> group_one_depth_views = {};
  ID3D11Texture2D* group_one_scene = nullptr;
  ID3D11ShaderResourceView* group_one_scene_srv = nullptr;
  // The player render whose group 2 made the copies.
  std::uint64_t group_one_copy_render = UINT64_MAX;
  // The scene depth as groups 1-2 left it, copied at group 3's begin in a player render upscaled at the group-6 call:
  // group 3's depth pass clears the depth the upscaler reads; and the render that copied it.
  ID3D11Texture2D* group_three_depth = nullptr;
  ID3D11ShaderResourceView* group_three_depth_srv = nullptr;
  std::uint64_t group_three_depth_render = UINT64_MAX;
  // The player render whose group 1 effect call held a group-1 effect: that call does not upscale; group 3's begin does,
  // or the group-6 call in a render without one.
  std::uint64_t group_three_upscale_render = UINT64_MAX;
  // The view of the last resolve.
  ViewMatrices previous_view = {};
  // The player's view by view state: its latest record and the one before.
  std::unordered_map<std::uintptr_t, std::array<PlayerView, 2>> player_views;
  // The view state and the view of the player render running, from its InitViews.
  std::uintptr_t player_view_state = 0u;
  std::uintptr_t player_view = 0u;
  // The NDC jitter of this player render's view and of the previous player render's (x, y, previous x, previous y), for
  // the motion shaders' b12.
  ID3D11Buffer* jitter_buffer = nullptr;
  // The back buffer's size, from the last Present.
  float render_width = 0.f;
  float render_height = 0.f;
  // Player renders whose Render returned: the frame. What the render thread records between two player renders carries
  // the frame of the next one.
  std::uint64_t player_render = 0u;
#ifndef NDEBUG
  // The current engine tick's player renders and their FViewport::Draw callers, in order.
  std::uint32_t player_renders_in_tick = 0u;
  std::vector<std::uint8_t> tick_player_render_callers;
#endif
  std::uint64_t last_resolve_frame = UINT64_MAX;
  // Last frame that attempted a resolve: one attempt per frame.
  std::uint64_t last_attempt_frame = UINT64_MAX;
  std::uint64_t last_logged_frame = 0u;
  // Diagnostics, logged once per 120 frames.
  // Entries of the post-process runner's group-6 call in a player render.
  std::uint32_t runner_entries = 0u;
  std::uint32_t resolves = 0u;
  // The render thread waited for the host's answer, in milliseconds.
  double host_wait_milliseconds = 0.0;
  double host_wait_max_milliseconds = 0.0;
  std::uint32_t motion_draws = 0u;
  std::uint32_t motion_fallbacks = 0u;
  std::array<std::uint32_t, static_cast<std::size_t>(Skip::COUNT)> skips = {};
  // Skip and shader pairs whose first case the debug log already named.
  std::unordered_set<std::uint64_t> logged_skips;
  // Debug log: CPU-built draws captured and with last frame's positions.
  std::uint32_t cpu_built_captures = 0u;
  std::uint32_t cpu_built_with_history = 0u;
#ifndef NDEBUG
  // Debug log: streams and index buffers the engine wrote this frame whose last frame's bytes the replay without a draw's
  // own last frame could not take (none kept, drawn at another binding, or no copy), by the return address of their last
  // lock (0: a DYNAMIC buffer without a lock record); a draw's own last frame may still take them.
  std::map<std::uintptr_t, std::uint32_t> unreplayed_stream_writers;
  // Debug log: the engine's skinned mesh updates, and those that ran inside a player render, after its first draws may
  // have read the dynamic data they replace.
  std::uint64_t skinned_mesh_updates = 0u;
  std::uint32_t skinned_mesh_updates_in_player_render = 0u;
  // Debug log: draws of replayed passes binding a DYNAMIC buffer no engine lock wrote, outside the RHI's draws from CPU data
  // and the sprite, beam, trail and flare factories (whose ring buffers the RHI fills), by vertex shader.
  std::map<std::uint32_t, std::uint32_t> dynamic_streams_without_writes;
  // Debug log: tessellated draws that reached capture, the most in one frame, and the shaders of those draws.
  std::uint32_t tessellated_captures = 0u;
  std::uint32_t tessellated_frame_captures = 0u;
  std::uint32_t tessellated_frame_captures_max = 0u;
  std::unordered_map<std::uint64_t, TessellatedDrawLog> tessellated_draws;
  std::array<std::uint32_t, static_cast<std::size_t>(HistoryMiss::COUNT)> history_misses = {};
  // Debug log: constant slots a tessellated draw's velocity copies read that had no engine bytes at its capture, by
  // (stage, slot, vertex shader); domain shader slot 10 bound with another buffer than the RHI's slot 10 buffer, by vertex
  // shader; that buffer's byte width at its first capture in the window (0: none seen); the kept bytes against the game's
  // last upload to the bound buffer, by stage * 16 + slot (equal, differing, no upload recorded); the first differing.
  std::map<std::tuple<std::size_t, UINT, std::uint32_t>, std::uint32_t> constant_slots_without_engine_bytes;
  std::map<std::uint32_t, std::uint32_t> other_domain_slot_10_buffers;
  UINT slot_10_buffer_bytes = 0u;
  std::map<std::uint32_t, std::array<std::uint32_t, 3>> kept_constants_against_upload;
  std::vector<std::string> kept_constants_notes;
  // Draws at the draw against another depth than the frame's first one, which the check before the upscaler tests against.
  std::uint32_t other_depth_draws = 0u;
  // Debug log: skinned and moved static draws that streamed out last frame's shape from engine data, tessellated draws
  // whose last frame's constants were rebuilt from it, and why others found no last frame.
  std::uint32_t skinned_replays = 0u;
  std::uint32_t static_replays = 0u;
  std::uint32_t tessellated_rebuilds = 0u;
  // Debug log: rope draws in the player's view that streamed out last frame's shape from their cached build, those that
  // kept the mask, and of those the ones drawing the build their proxy drew last render.
  std::array<std::uint32_t, 3> rope_draws = {};
  // Debug log: player-view rope draws of a build their proxy did not draw last render, by class: with motion, then masked
  // by miss.
  std::array<std::array<std::uint32_t, static_cast<std::size_t>(RopeRebuildMiss::COUNT) + 1u>, static_cast<std::size_t>(RopeClass::COUNT)> rope_rebuild_draws = {};
  // Debug log: draws of a re-attach shown nowhere last frame that may keep the camera's motion: tessellated ones on the
  // player view's depth and those of them masked; those the static routing leaves unrouted (static shader, or no object
  // transform rows of this frame).
  struct ReattachShownNowhere {
    std::uint32_t tessellated = 0u;
    std::uint32_t tessellated_masked = 0u;
    std::uint32_t unrouted = 0u;
  } reattach_shown_nowhere;
  // Debug log, for non-skinned draws over vertex streams the CPU did not write: those routed by the engine's transform
  // update or re-attach, as mesh particles, as APEX scene proxy draws and as shader-animated; those left on the camera's motion without either,
  // with those of them whose proxy LocalToWorld (+0x10) differs from the previous player render's anyway and those whose
  // element LocalToWorld is not the proxy's, per proxy vtable with the first scene info; those without a scene info.
  // Each primitive's proxy LocalToWorld as its first such draw of a player render saw it, by the render's parity.
  struct RigidRouting {
    struct SeenTransform {
      std::uint64_t frame = UINT64_MAX;
      std::array<float, 16> local_to_world = {};
    };
    std::uint32_t routed_by_record = 0u;
    std::uint32_t routed_particles = 0u;
    std::uint32_t routed_apex = 0u;
    std::uint32_t routed_animated = 0u;
    std::uint32_t not_moving = 0u;
    std::uint32_t without_scene_info = 0u;
    std::unordered_map<std::uintptr_t, std::array<SeenTransform, 2>> proxy_transforms_seen;
    std::map<std::uintptr_t, std::pair<std::uint32_t, std::uintptr_t>> changed_without_record;
    std::map<std::uintptr_t, std::pair<std::uint32_t, std::uintptr_t>> element_not_proxy;
  } rigid_routing;
  // Debug log: records the render thread erased at their engine objects' ends: time reads, wind-source lists, drawn pools,
  // CPU-instanced emitters, drawn material entries, and hashed-key records by the kind of the object that ended.
  struct EndedRecords {
    std::uint32_t time_reads = 0u;
    std::uint32_t wind_source_lists = 0u;
    std::uint32_t pools = 0u;
    std::uint32_t instanced_emitters = 0u;
    std::uint32_t material_entries = 0u;
    std::array<std::uint32_t, static_cast<std::size_t>(KeyedObject::COUNT)> keyed = {};
  } ended_records;
  std::array<std::uint32_t, static_cast<std::size_t>(PreviousMiss::COUNT)> previous_misses = {};
  std::uint32_t apex_chunk_draws_with_own = 0u;
  // Depth-writing draws of non-mesh particle vertex factories, by (vertex factory type image offset, vertex shader hash).
  std::map<std::pair<std::uintptr_t, std::uint32_t>, std::uint32_t> particle_sprite_depth_draws;
  // Rebuild check: captured draws' values by draw key and frame parity, and the results by stage * 16 + slot (stage 3: a
  // moved static mesh's object constants).
  std::unordered_map<std::uint64_t, std::array<DrawConstants, 2>> draw_constants;
  // Why the material values did not serve: no material Set of the draw's proxy for the stage this render, no values of
  // last render, a binding entry outside the values or the slot, no material SetMesh of the draw's scene info for the
  // stage this render, a SetMesh parameter the stage reads without last render's value, or the domain shader's
  // LocalToWorld-derived parameter of a draw whose LocalToWorld changed since last render.
  std::array<std::uint32_t, 6> material_history_misses = {};
#ifndef NDEBUG
  // The draws' "none of last render" misses, by LastDrawnMiss.
  std::array<std::uint32_t, static_cast<std::size_t>(LastDrawnMiss::COUNT)> last_drawn_misses = {};
  // The draws' material values taken from the proxy's last render, by the scene info's LastDrawnMiss they replaced.
  std::array<std::uint32_t, static_cast<std::size_t>(LastDrawnMiss::COUNT)> proxy_fallbacks = {};
  std::unordered_map<std::uintptr_t, SceneInfoDraws> scene_info_draws;
  std::map<NotDrawnLastRenderNote, std::uint32_t> not_drawn_last_render_notes;
  // Draws' SetMesh parameters without a value of last render, by how they got one or why not.
  std::array<std::uint32_t, static_cast<std::size_t>(SetMeshFallback::COUNT)> set_mesh_fallbacks = {};
  // Draws without last render's value of a SetMesh parameter, by parameter (MESH_PARAMETER_BYTES order).
  std::array<std::uint32_t, 6> set_mesh_misses_by_parameter = {};
  // Draw stages whose proxy was drawn in no scene info's stage and pass last render, by whether this render's values were
  // taken or which input may have changed.
  std::array<std::uint32_t, static_cast<std::size_t>(UnchangedMaterial::COUNT)> unchanged_materials = {};
  // Draw stages whose bound values differ from last render's draw while every input reads unchanged.
  std::uint32_t unchanged_material_value_changes = 0u;
  // Rebuilt draws' stages whose proxy no draw had last render and whose inputs changed only in their times, by the
  // evaluation at last render's times.
  std::array<std::uint32_t, static_cast<std::size_t>(UnchangedMaterial::COUNT)> evaluated_stages = {};
#endif
  // Material Sets that evaluated into a temporary instead of the proxy's cache, so left no values.
  std::uint32_t temporary_material_sets = 0u;
  // Ocean draws in the player render by draw (Waves, Skirt) and OceanMotion.
  std::array<std::array<std::uint32_t, static_cast<std::size_t>(OceanMotion::COUNT)>, 2> ocean_motions = {};
  // Slots rebuilt from the primitive's own last frame and from its material's values.
  std::array<std::uint32_t, 2> rebuild_sources = {};
  // Mesh draws the history collector passed over: before their view family's view this frame, or in a family without the
  // player's view last frame either; and those it took from a view with another PreViewTranslation than its family's.
  std::array<std::uint32_t, 2> history_skips = {};
  std::uint32_t other_translation_history_draws = 0u;
  // A view family whose draws the engine's view setup named drew into a render-size depth before the resolve this log
  // window: its draws, the frames it drew in and those it drew first in; its draws whose view differs from the family's
  // record (another view of the family) and those the material setup named another family for; its records checked
  // against the engine's upload of the recording draw's VS b1 that frame, those that differed and the largest upload's
  // floats (the record holds 24); from the last draw with another view, its vertex shader, whether the engine set up its
  // material, the VS b1 rows (bits) that differ from the record and its PreViewTranslation; and from the last frame it
  // drew in, its first draw's vertex shader, PreViewTranslation and first color target.
  struct ViewFamilyTally {
    std::uint32_t draws = 0u;
    std::uint32_t frames = 0u;
    std::uint32_t first_frames = 0u;
    std::uint32_t other_view_draws = 0u;
    std::uint32_t setup_family_mismatches = 0u;
    std::uint32_t upload_checks = 0u;
    std::uint32_t upload_mismatches = 0u;
    std::size_t upload_floats = 0u;
    std::uint32_t other_view_vertex_shader = 0u;
    bool other_view_setup = false;
    std::uint32_t other_view_rows = 0u;
    std::array<float, 3> other_view_translation = {};
    std::uint64_t frame = UINT64_MAX;
    std::uint32_t vertex_shader = 0u;
    std::array<float, 3> translation = {};
    D3D11_TEXTURE2D_DESC target = {};
  };
  std::map<std::uintptr_t, ViewFamilyTally> view_families;
  // The last frame a view family was tallied in, which makes the next family the frame's first.
  std::uint64_t view_family_frame = UINT64_MAX;
  // Each draw key's occurrences last frame, for the notes on draws without last frame's positions.
  std::unordered_map<std::uint64_t, std::uint32_t> previous_draw_occurrences;
  // Notes on shader-animated draws without last frame's positions this log window, kept apart from history_notes' eight.
  std::uint32_t position_notes = 0u;
  // Up to eight sample notes per log window on draws without history.
  std::vector<std::string> history_notes;
  // Moving draws that marked their mask without motion: tessellated, skinned, moved static, shader-animated, other.
  std::array<std::uint32_t, 5> masks_without_motion = {};
  // The same masks by what the draw was: kind, where the mask was drawn, shader, instances, CPU uploads and engine setup.
  std::unordered_map<std::string, std::uint32_t> mask_notes;
  std::map<std::uint32_t, RebuildCheck> rebuild_checks;
  // Shadow replay: its stream-out target, the samples by frame % 3 (read at the start of the player render three renders later) and source,
  // the tallies by source, and the candidates by source this frame and last: a frame samples, per source, the candidate
  // whose number is the cursor modulo last frame's count.
  ID3D11Buffer* shadow_positions = nullptr;
  std::array<std::array<ShadowSample, SHADOW_SOURCE_NAMES.size()>, 3> shadow_samples = {};
  std::array<ShadowTally, SHADOW_SOURCE_NAMES.size()> shadow_tallies = {};
  std::array<std::uint32_t, SHADOW_SOURCE_NAMES.size()> shadow_candidates = {};
  std::array<std::uint32_t, SHADOW_SOURCE_NAMES.size()> previous_shadow_candidates = {};
  std::uint32_t shadow_cursor = 0u;
  // Transform note: the traces by scene info, the counts (TRANSFORM_NOTE_NAMES) and up to four sample notes per log window.
  std::unordered_map<std::uintptr_t, std::array<TransformTrace, 2>> transform_traces;
  std::array<std::uint32_t, TRANSFORM_NOTE_NAMES.size()> transform_note = {};
  std::vector<std::string> transform_samples;
  // The proxy vtables of the differing draws, with their counts.
  std::unordered_map<std::uintptr_t, std::uint32_t> transform_proxy_vtables;
  // Draw bracket, per log window: the render thread's own tickable ticks (no engine tick); ticks by their player renders
  // (0, 1, more); ticks by how they started (the tick's command, inline without a rendering thread); Renders run inside
  // BeginRenderingViewFamily; scene renders by kind (player, extra family, capture) and Presents; the engine frame's steps between
  // consecutive player renders (1, 2, other); DrawMesh brackets by pass, from a return address not in the caller table,
  // and without a material setup; setups DrawMesh dropped as another element's (material, transform, skinned); D3D draws
  // in a scene render outside any bracket, and draws drawn into the character targets, by vertex shader; in Debug,
  // player renders by the FViewport::Draw call their renderer was built in.
  struct DrawBracketTally {
    std::uint32_t render_thread_ticks = 0u;
    std::array<std::uint32_t, 3> ticks_by_player_renders = {};
    std::array<std::uint32_t, 2> ticks_by_start = {};
    std::uint32_t renders_inside_view_family_call = 0u;
    std::array<std::uint32_t, 3> renders = {};
    std::uint32_t presents = 0u;
    std::array<std::uint32_t, 3> engine_frame_steps = {};
    std::array<std::uint32_t, MESH_PASS_NAMES.size()> brackets = {};
    std::uint32_t unknown_callers = 0u;
    std::uint32_t without_material = 0u;
    std::array<std::uint32_t, 3> dropped_setups = {};
    std::unordered_map<std::uint32_t, std::uint32_t> unbracketed_draws;
    std::unordered_map<std::uint32_t, std::uint32_t> character_draws;
#ifndef NDEBUG
    std::array<std::uint32_t, VIEWPORT_DRAW_NOT_HOOKED + 1u> player_renders_by_viewport_draw = {};
    // Player renders by their group-6 runner entries (0, 1, more); draws after the fog by their outermost bracket; draws
    // marked by the brackets against draws after a VS 0x355E3384 draw in the same player render (both, brackets only,
    // that draw only).
    std::array<std::uint32_t, 3> player_renders_by_runner_entries = {};
    std::array<std::uint32_t, AFTER_FOG_BRACKET_NAMES.size()> after_fog_draws = {};
    std::array<std::uint32_t, 3> after_fog_against_fog_draw = {};
    // Draws in depth priority groups 2-5: without a material set up for them, whose material's pixel constants read no
    // time, that read it, and of those drawn again into the effect color.
    std::array<std::uint32_t, 4> later_group_time_walks = {};
    // Player renders upscaled and draws replayed, by the upscaler's place (group 1's effect call, group 3's begin, the
    // group-6 call); group 1's copies at group 2's begin in player renders that entered the upscaler at group 1's effect
    // call; those renders upscaled at the group-6 call.
    std::array<std::uint32_t, 3> upscales_by_place = {};
    std::array<std::uint32_t, 3> replayed_draws_by_place = {};
    std::uint32_t group_one_copies_after_effect_entry = 0u;
    std::uint32_t group6_upscales_after_effect_entry = 0u;
    // Upscaler entries with the scene color surface's render target view bound as a render target, and without;
    // the prepare pass's scene input slot after binding: the surface's view, none, another view.
    std::array<std::uint32_t, 2> entries_by_surface_bound = {};
    std::array<std::uint32_t, 3> prepare_scene_slot = {};
    // The engine's pixel texture binds: the material's 2D and cube textures by MaterialPixelSet (outside the twins'
    // window, with the twins, of an unbiased material), then biased binds of a sampler without a twin; every other bind.
    std::array<std::uint32_t, 4> material_texture_binds = {};
    std::uint32_t other_pixel_texture_binds = 0u;
    // Player renders with group 1's copies; their replayed draws given the depth copy, keeping their own depth view (not a
    // view of the engine's depth texture), and without a depth view.
    std::uint32_t group_one_copies = 0u;
    std::array<std::uint32_t, 3> replayed_depth_views = {};
    // Upscales that read the scene depth copied at group 3's begin; upscales whose view family's show flags have bit
    // 0x800000 (the base pass then writes no depth); group 1's Translucency calls in player renders with a view whose
    // translucency prepass list (+0x7CC) or post-translucency depth list (+0x7D8) holds primitives, and their summed counts.
    std::uint32_t group_three_depth_upscales = 0u;
    std::uint32_t upscales_without_base_pass_depth = 0u;
    std::array<std::uint32_t, 2> translucency_depth_list_calls = {};
    std::array<std::uint32_t, 2> translucency_depth_list_primitives = {};
    // Museum glass translucency DrawDynamicMesh calls, those of a primitive moved this frame, material chains cut at
    // MAX_FORWARDING_PROXIES links; its draws drawn into the glass depth with depth test less, less or equal; its draws
    // without a glass depth: another depth test, a geometry or hull shader bound, no glass depth shader for the vertex
    // shader's position register, after the upscale attempt or without a resolve at the previous player render.
    std::array<std::uint32_t, 9> museum_glass = {};
#endif
  } draw_bracket;
#ifndef NDEBUG
  std::uint32_t runner_entries_in_render = 0u;
  // The player render of the last draw of the fog's vertex shader.
  std::uint64_t fog_draw_render = UINT64_MAX;
#endif
  // The engine frame of the player's last render.
  std::optional<std::uint32_t> player_engine_frame;
  // Captured draws whose draw key came before in the frame; of those that reached a history decision, with their own last
  // frame and without.
  struct RepeatedKeyDraws {
    std::uint32_t all = 0u;
    std::uint32_t with_own = 0u;
    std::uint32_t without_own = 0u;
  } repeated_key_draws;
#ifndef NDEBUG
  // Each draw key without the mesh element's vertex factory (+0x84), this frame and last.
  std::unordered_set<std::uint64_t> factory_free_keys;
  std::unordered_set<std::uint64_t> previous_factory_free_keys;
  // Captured draws per log window, by path (instanced pool, per-particle mesh emitter, other) and DrawMesh pass: those
  // whose draw key was not drawn last frame, and of those, those whose key without the vertex factory was.
  struct KeyContinuity {
    std::array<std::array<std::uint32_t, static_cast<std::size_t>(MeshPass::COUNT)>, 3> new_keys = {};
    std::array<std::array<std::uint32_t, static_cast<std::size_t>(MeshPass::COUNT)>, 3> factory_only = {};
  } key_continuity;
  // The key parts of each pool's draws, this frame and last, by the pool.
  std::unordered_map<std::uintptr_t, std::vector<DrawKeyParts>> pool_key_parts;
  std::unordered_map<std::uintptr_t, std::vector<DrawKeyParts>> previous_pool_key_parts;
  // Pool draws per log window whose key was not drawn last frame: their pool not drawn last frame, compared with the
  // closest of last frame's draws of their pool, and per key part, those compared that differ in it.
  struct PoolKeyChanges {
    std::uint32_t pool_not_drawn = 0u;
    std::uint32_t compared = 0u;
    std::array<std::uint32_t, std::tuple_size_v<DrawKeyParts>> parts = {};
  } pool_key_changes;
#endif
  // Mesh particle draws per log window: by the emitter's per-particle loop, those whose draw key came before in the frame,
  // and by the emitter's other renderers. Instanced draws, counted at every draw: without the pool's record, without last
  // frame's records paired (the pool not drawn last frame, or its update or pairing not kept); of a pool's captured draws: without a bound stream of the engine's
  // instance buffer or with a draw count other than the engine's; by their vertex shader's instanced translation
  // parameter: none kept, one kept, of those conflicting, size 0, the RHI copy too short for it, and the RHI copy at its
  // offset not the view's PreViewTranslation plus the emitter's ZOffset; and of their instances, those replayed from last frame's records and those excluded (no record
  // of the same particle last frame).
  struct ParticleDraws {
    std::uint32_t per_particle = 0u;
    std::uint32_t repeated_key = 0u;
    std::uint32_t instanced = 0u;
    std::uint32_t instanced_without_pool = 0u;
    std::uint32_t instanced_without_last_frame = 0u;
    std::uint32_t instanced_without_stream = 0u;
    std::uint32_t instanced_without_parameter = 0u;
    std::uint32_t instanced_with_parameter = 0u;
    std::uint32_t instanced_conflicting_parameter = 0u;
    std::uint32_t instanced_unwritten_parameter = 0u;
    std::uint32_t instanced_unreadable_translation = 0u;
    std::uint32_t instanced_other_translation = 0u;
    std::uint32_t instances = 0u;
    std::uint32_t instances_replayed = 0u;
    std::uint32_t instances_excluded = 0u;
    // Instanced captures of a pool whose draw key came before in the frame; at the pairing of a pool's instances with last
    // frame's records, those whose id was added after last frame's update and those whose id is held twice in either
    // update; one note on a draw whose translation is not the view's translation plus ZOffset; the instanced translation
    // parameter (slot, byte offset, size, conflicting) each vertex shader of those draws was first drawn with.
    std::uint32_t instanced_repeated_key = 0u;
    std::uint32_t instances_added_since = 0u;
    std::uint32_t instances_repeated_id = 0u;
    std::uint32_t cpu_instanced = 0u;
    std::uint32_t cpu_instanced_without_last_frame = 0u;
    std::uint32_t cpu_instanced_without_stream = 0u;
    std::uint32_t cpu_instanced_without_parameter = 0u;
    std::uint32_t cpu_instanced_other_translation = 0u;
    std::uint32_t cpu_instances = 0u;
    std::uint32_t cpu_instances_replayed = 0u;
    std::uint32_t cpu_instances_excluded = 0u;
    std::uint32_t cpu_instances_repeated_key = 0u;
    // Depth-writing draws of the sprite vertex factory, those whose quads' particles were named (the fill's slots and the
    // emitter data's record), those replayed from last render's quads, and their quads replayed and excluded.
    std::uint32_t sprite_depth_draws = 0u;
    std::uint32_t sprite_depth_draws_named = 0u;
    std::uint32_t sprite_draws_replayed = 0u;
    std::uint32_t sprite_quads_replayed = 0u;
    std::uint32_t sprite_quads_excluded = 0u;
    std::string translation_sample;
    std::map<std::uint32_t, std::array<std::uint16_t, 4>> translation_parameters;
    std::uint32_t other_path = 0u;
    // Mesh emitter Renders without the add-on's Init record of their emitter data: no Init (no mesh), or the record could
    // not be kept.
    std::uint32_t renders_without_init_record = 0u;
  } particle_draws;
  // APEX draws over a bone buffer the game thread writes: the write count each palette array had at its last draw, and
  // per log window those draws, those written since their last draw, and of those, with their own last frame and without.
  std::unordered_map<std::uintptr_t, std::uint32_t> apex_seen_writes;
  struct ApexOffThreadDraws {
    std::uint32_t over = 0u;
    std::uint32_t written = 0u;
    std::uint32_t with_own = 0u;
    std::uint32_t without_own = 0u;
  } apex_off_thread_draws;
#endif
  std::uint32_t recorded_particle_draws = 0u;
  // Per-object motion of skinned draws: previous minus current NDC, cleared to CHARACTER_MOTION_UNKNOWN.
  ID3D11Texture2D* character_motion = nullptr;
  ID3D11RenderTargetView* character_motion_rtv = nullptr;
  ID3D11ShaderResourceView* character_motion_srv = nullptr;
  // Device depth of the moving draws in the end-of-frame batch (0 elsewhere): their materials write other data into the
  // scene alpha.
  ID3D11Texture2D* character_depth = nullptr;
  ID3D11RenderTargetView* character_depth_rtv = nullptr;
  ID3D11ShaderResourceView* character_depth_srv = nullptr;
  ID3D11VertexShader* motion_vertex_shader = nullptr;
  ID3D11PixelShader* motion_pixel_shader = nullptr;
  ID3D11InputLayout* motion_input_layout = nullptr;
  // Clip positions of draws that keep nothing, streamed out for their mask only: reused every frame, the first
  // mask_positions_used taken this frame.
  std::vector<ID3D11Buffer*> mask_positions;
  std::size_t mask_positions_used = 0u;
  // This frame's non-tessellated draws with motion, drawn in one pass before the upscaler reads the motion targets (their
  // objects referenced).
  std::vector<MotionBatch> motion_batches;
  // The view buffers of this frame and the previous frame, from the frame's first batched draw.
  ID3D11Buffer* batch_view = nullptr;
  ID3D11Buffer* batch_previous_view = nullptr;
  // A read-only view of a batch's depth: the motion pass only tests depth, and a writable view would unbind the depth
  // wherever the game reads it as a texture at the time. Kept while the depth and its view description stay the same.
  ID3D11DepthStencilView* read_only_depth_view = nullptr;
  std::unordered_map<std::uint64_t, CapturedConstants> captured_constants;
  // Each primitive section's recorded constants, by PrimitiveKey.
  std::unordered_map<std::uint64_t, RecordedConstants> primitive_constants;
  // The keys of the hashed-key records (by HashedRecord) listed under each engine object among their key parts, by the
  // object's kind and the object: its end erases them.
  std::array<std::unordered_map<std::uint64_t, std::array<std::vector<std::uint64_t>, static_cast<std::size_t>(HashedRecord::COUNT)>>,
             static_cast<std::size_t>(KeyedObject::COUNT)>
      listed_keys;
  // The material values each scene info's draws read in the vertex (0), hull (1) and domain (2) stages, by scene info.
  std::unordered_map<std::uintptr_t, std::vector<DrawnMaterialValues>> drawn_material_values;
  // By frame parity, the player render whose history records (material values, SetMesh values, slot 10 fills, sprite
  // quads) were dropped: the render after it rebuilds from none of that render's records.
  std::array<std::uint64_t, 2> lost_history_renders = {UINT64_MAX, UINT64_MAX};
  // Each FMaterial's stage expressions read for the engine's time, by FMaterial.
  std::unordered_map<std::uintptr_t, MaterialTimeReads> material_time_reads;
  // The material SetMesh parameters' values by scene info * 8 + parameter (MESH_PARAMETER_BYTES order) and frame parity.
  std::unordered_map<std::uint64_t, std::array<MeshParameterValue, 2>> mesh_parameter_values;
  // Each scene's wind-source list at the player renders, by scene and frame parity.
  std::unordered_map<std::uintptr_t, std::array<WindSourceList, 2>> wind_source_lists;
  // Interactive foliage values before their first update after a player render, by proxy.
  std::unordered_map<std::uintptr_t, FoliageBeforeUpdate> foliage_before_updates;
  // Rope proxies' mesh builds, by proxy.
  std::unordered_map<std::uintptr_t, RopeBuilds> rope_builds;
  // The player render before which the engine's add command added each scene info, by scene info.
  std::unordered_map<std::uintptr_t, std::uint64_t> added_scene_infos;
  // The rendering thread's starts at the player renders, by frame parity.
  std::array<CountAtPlayerRender, 2> rendering_thread_starts;
  // By frame parity, the player render if it started resolving (UINT64_MAX: it did not): the transform updates after
  // that start, up to the next player render, were recorded.
  std::array<std::uint64_t, 2> resolving_renders = {UINT64_MAX, UINT64_MAX};
  // The player renderer's view family times at the player renders, by frame parity.
  std::array<TimesAtPlayerRender, 2> render_times;
  // Stage values evaluated at last render's times this render, by proxy * 4 + stage.
  std::unordered_map<std::uint64_t, LastTimesValues> last_times_values;
  // The view origin of the LOD fade in the player's view at the player renders, by frame parity.
  std::array<ViewOriginAtPlayerRender, 2> lod_fade_origins;
  // Last render's LOD fade by view distance computed this render, by scene info: the value its draws read.
  std::unordered_map<std::uintptr_t, float> last_render_lod_fades;
  // The engine's UnselectedMaterialColor at the player renders, by frame parity.
  std::array<ColorAtPlayerRender, 2> unselected_material_colors;
  // The slot 10 constants of each depth priority group's base pass fill, by group and frame parity.
  std::unordered_map<std::uint32_t, std::array<GroupConstants, 2>> group_constants;
  // Last frame's values of a tessellated draw's constant slots, by stage * 16 + slot: its own kept engine bytes or rebuilt
  // from its material's history, uploaded before the draw that reads them.
  std::unordered_map<std::uint32_t, ID3D11Buffer*> previous_slot_constants;
  // Last render's slot 10 fill of a rebuilt draw's depth priority group, bound in the vertex and domain stages.
  ID3D11Buffer* previous_group_constants = nullptr;
  // Object constants (VS b7) with last frame's LocalToWorld rows, for a moved static mesh or tessellated draw without its
  // own last frame.
  ID3D11Buffer* previous_object_transform = nullptr;
  // The GPU-skinned mesh objects the engine updated this frame, by address, with the pose each showed until then.
  std::unordered_map<std::uintptr_t, ReplacedPose> replaced_poses;
  // The bone palette arrays rewritten this frame, by address, with the rows each held until then.
  std::unordered_map<std::uintptr_t, ReplacedPalette> replaced_palettes;
  // Primitives the engine moved this frame, by scene info.
  std::unordered_map<std::uintptr_t, ProxyTransform> proxy_transforms;
  // By frame parity, the LocalToWorld each mesh particle was drawn with, by its scene info, emitter and slot; a slot's
  // record holds one particle at a time.
  std::unordered_map<std::uint64_t, std::array<DrawnTransform, 2>> particle_transforms;
  // Last frame's bone palette for a skinned draw without its own, uploaded before the draw that reads it.
  ID3D11Buffer* previous_palette = nullptr;
  // Last frame's morph deltas of a skinned replay, rebuilt from the engine's inputs, and what they were rebuilt from.
  ID3D11Buffer* previous_morph_deltas = nullptr;
  MorphDeltasSource previous_morph_deltas_source;
  // Last frame's vertices of a rope draw rebuilt from its proxy's previous build, uploaded before the replay that reads
  // them, and the draw they were uploaded for.
  ID3D11Buffer* previous_rope_vertices = nullptr;
  RopeVerticesSource previous_rope_vertices_source;
  // A pool's instanced draw: last frame's records of its instances, bound in the instance slot, and the VS slot of its
  // shader's instanced translation parameter with last frame's PreViewTranslation and ZOffset at its offset, uploaded
  // before the replay that reads them.
  ID3D11Buffer* previous_instances = nullptr;
  ID3D11Buffer* previous_translation_constants = nullptr;
  // Each Ocean draw by proxy * 2 + draw (Waves 0, Skirt 1) and frame parity; last render's b0 and the map from this
  // render's grid to last render's, uploaded before an Ocean draw's motion; and the Waves and Skirt motion vertex shaders.
  std::unordered_map<std::uint64_t, std::array<OceanDraw, 2>> ocean_draws;
  ID3D11Buffer* previous_ocean_constants = nullptr;
  ID3D11Buffer* ocean_grid_constants = nullptr;
  std::array<ID3D11VertexShader*, 2> ocean_motion_shaders = {};
  // Per pool, its last two player renders whose Render drew its instances (instanced path, valid data, instances): the
  // update the first such Render of the render drew, the emitter's ZOffset then, and for a pool also drawn the render
  // before, this render's instances as that one showed them.
  struct DrawnPool {
    std::uint64_t frame = UINT64_MAX;
    std::shared_ptr<const PoolUpdate> update;
    float z_offset = 0.f;
    std::shared_ptr<const PoolLastFrame> last_frame;
  };
  std::unordered_map<std::uintptr_t, std::array<DrawnPool, 2>> drawn_pools;
  // Per CPU-instanced mesh emitter instance (RenderInstanced 0xA5D2C0), its last two player renders that reached a
  // replayed depth draw: its instance snapshot and paired last frame.
  struct DrawnInstancedEmitter {
    std::uint64_t frame = UINT64_MAX;
    std::shared_ptr<const CpuInstancedSnapshot> snapshot;
    std::shared_ptr<const PoolLastFrame> last_frame;
  };
  std::unordered_map<std::uintptr_t, std::array<DrawnInstancedEmitter, 2>> drawn_instanced_emitters;
  // By frame parity, the player render's depth-writing sprite draws: each quad's four vertices by its particle (emitter
  // instance, slot, the slot's spawn serial) and each emitter instance's VS b0; and last render's quads of a sprite draw
  // and the instance's b0, uploaded before the replay that reads them.
  struct DrawnSpriteQuads {
    std::uint64_t frame = UINT64_MAX;
    // A particle's quad as its first draw of the render wrote it; ambiguous where a later fill wrote other bytes.
    struct Quad {
      std::array<std::byte, SPRITE_QUAD_BYTES> vertices = {};
      bool ambiguous = false;
    };
    std::unordered_map<std::uint64_t, Quad> quads;
    // VS b0 by emitter instance and vertex shader; invalid where the render's draws read other values in the rows the
    // shader declares, or a draw's record failed.
    struct Constants {
      std::vector<float> values;
      bool invalid = false;
    };
    std::unordered_map<std::uint64_t, Constants> constants;
  };
  std::array<DrawnSpriteQuads, 2> drawn_sprite_quads;
  ID3D11Buffer* previous_sprite_vertices = nullptr;
  ID3D11Buffer* previous_sprite_constants = nullptr;
  // The engine's RHI, set at device init: it keeps the CPU copies of constant buffers.
  void* shader_state_rhi = nullptr;
  // The depth the masks and motion drawn at their draws this frame were tested against (referenced; the frame's first):
  // the check before the upscaler clears them where later draws hid them.
  ID3D11DepthStencilView* checked_depth_view = nullptr;
  // Velocity input layouts (the game's elements and their copies for last frame's streams) by elements and shader.
  std::unordered_map<std::uint64_t, ID3D11InputLayout*> velocity_input_layouts;
  // The velocity copies of a tessellated draw's vertex, hull and domain shaders, by the three shaders' hashes.
  std::unordered_map<std::uint64_t, VelocityPipeline> velocity_pipelines;
#ifndef NDEBUG
  // How often each draw key was seen this frame; a draw whose key repeats gets no last frame.
  std::unordered_map<std::uint64_t, std::uint32_t> draw_occurrences;
#endif
  // Engine-written vertex buffers' kept bytes as uploaded for replays, by the game's buffer, until it is destroyed.
  std::unordered_map<std::uint64_t, ReplayedStream> replayed_streams;
  // Each constant buffer's last whole upload, by handle, until the buffer is destroyed.
  std::unordered_map<std::uint64_t, UploadedConstants> uploaded_constants;
  // The depth view last checked for static meshes this frame (compared only, not held) and whether it is the main one.
  ID3D11DepthStencilView* static_depth_view = nullptr;
  bool static_depth_view_main = false;
  std::uint64_t static_depth_frame = UINT64_MAX;
  // Full-resolution mask of skinned draws (characters, the cape), marked by drawing them a second time into it.
  ID3D11Texture2D* character_mask = nullptr;
  ID3D11RenderTargetView* character_mask_rtv = nullptr;
  ID3D11ShaderResourceView* character_mask_srv = nullptr;
  // The mask drawn at a draw, by the register of the game's SV_Position output it reads its depth from.
  std::array<ID3D11PixelShader*, D3D11_VS_OUTPUT_REGISTER_COUNT> character_mask_shaders = {};
  std::bitset<D3D11_VS_OUTPUT_REGISTER_COUNT> character_mask_failures;
  // The glass depth drawn at a museum glass draw, by the register of the game's SV_Position output, and its MIN blend.
  std::array<ID3D11PixelShader*, D3D11_VS_OUTPUT_REGISTER_COUNT> glass_depth_shaders = {};
  std::bitset<D3D11_VS_OUTPUT_REGISTER_COUNT> glass_depth_failures;
  ID3D11BlendState* glass_depth_blend_state = nullptr;
  ID3D11PixelShader* batched_mask_shader = nullptr;
  ID3D11DepthStencilState* character_mask_depth_state = nullptr;
  // A tessellated draw's motion from its velocity copies, and the check that clears it where a later draw hid it, drawn
  // at the device depth the motion wrote where that is farther than the final depth.
  ID3D11PixelShader* velocity_pixel_shader = nullptr;
  ID3D11PixelShader* velocity_check_shader = nullptr;
  ID3D11DepthStencilState* velocity_check_depth_state = nullptr;
};

struct UpscalingConstants {
  std::array<float, 16> view_to_previous_clip = {};
  std::array<float, 4> projection_terms = {};
  float character_mask_valid = 0.f;
  std::array<float, 2> jitter_pixels = {};
  float depth_history_valid = 0.f;
  std::array<float, 2> previous_jitter_pixels = {};
  float jitter_phase_count = 0.f;
  float jitter_sampled = 0.f;
  float fsr_masks = 0.f;
  float glass_depth_valid = 0.f;
  float motion_blur_tile_size = 0.f;
  float motion_blur_fps_scale = 0.f;
};

// The scene color surface the scene passes draw into: its render target view (+0x00), shader resource view (+0x0C) and
// texture (+0x18).
struct SceneColorSurface {
  ID3D11RenderTargetView* rtv = nullptr;
  ID3D11ShaderResourceView* srv = nullptr;
  ID3D11Texture2D* texture = nullptr;
};

// Empty before the engine made the scene color surface.
[[nodiscard]] static SceneColorSurface ReadSceneColorSurface() {
  const auto* surface = reinterpret_cast<const void*>(EngineField<std::uintptr_t>(reinterpret_cast<const void*>(game_image + SCENE_COLOR_SURFACE_OFFSET), 0u));
  if (surface == nullptr) return {};
  return {.rtv = EngineField<ID3D11RenderTargetView*>(surface, SCENE_COLOR_SURFACE_RTV_FIELD),
          .srv = EngineField<ID3D11ShaderResourceView*>(surface, SCENE_COLOR_SURFACE_SRV_FIELD),
          .texture = EngineField<ID3D11Texture2D*>(surface, SCENE_COLOR_SURFACE_TEXTURE_FIELD)};
}

// The scene depth texture the base passes draw into: its texture and the engine's shader resource view.
struct SceneDepthTexture {
  ID3D11Texture2D* texture = nullptr;
  ID3D11ShaderResourceView* srv = nullptr;
};

// Empty where the engine made the depth surface without a texture.
[[nodiscard]] static SceneDepthTexture ReadSceneDepthTexture() {
  const auto* depth_texture = reinterpret_cast<const void*>(EngineField<std::uintptr_t>(reinterpret_cast<const void*>(game_image + SCENE_DEPTH_TEXTURE_OFFSET), 0u));
  if (depth_texture == nullptr) return {};
  return {.texture = EngineField<ID3D11Texture2D*>(depth_texture, SCENE_DEPTH_TEXTURE_FIELD),
          .srv = EngineField<ID3D11ShaderResourceView*>(depth_texture, SCENE_DEPTH_SRV_FIELD)};
}

// A vertex shader's bytecode, until its first draw with motion creates the geometry shader that streams out its clip
// positions (null when that failed); one that hands its outputs to tessellation keeps it for its velocity copies.
struct MotionVertexShader {
  std::vector<std::uint8_t> code;
  ID3D11GeometryShader* stream_out_shader = nullptr;
  // The register of its SV_Position output; UINT32_MAX for a shader that hands its outputs to tessellation.
  std::uint32_t position_register = UINT32_MAX;
  // Declares vertex cb7, where static meshes keep their local-to-world rows.
  bool reads_object_transform = false;
  // The constant buffer slots it declares, a bit per slot (b1: the view), and the rows it declares in each.
  std::uint16_t constant_slots = 0u;
  std::array<std::uint16_t, VERTEX_CONSTANT_SLOTS> constant_rows = {};
};

// The game's hull and domain shaders' bytecode, for the velocity copies of the tessellated draws that use them.
struct MotionHullShader {
  std::vector<std::uint8_t> code;
  // The constant buffer slots it declares, a bit per slot, and the rows it declares in each.
  std::uint16_t constant_slots = 0u;
  std::array<std::uint16_t, VERTEX_CONSTANT_SLOTS> constant_rows = {};
};

struct MotionDomainShader {
  std::vector<std::uint8_t> code;
  // The register of its SV_Position output, which reaches the pixel shader when no geometry shader is bound.
  std::uint32_t position_register = UINT32_MAX;
  // The constant buffer slots it declares, a bit per slot, and the rows it declares in each.
  std::uint16_t constant_slots = 0u;
  std::array<std::uint16_t, VERTEX_CONSTANT_SLOTS> constant_rows = {};
};

// The game's shaders by bytecode CRC32.
struct MotionShaders {
  std::shared_mutex mutex;
  std::unordered_map<std::uint32_t, MotionVertexShader> vertex_shaders;
  std::unordered_map<std::uint32_t, MotionHullShader> hull_shaders;
  std::unordered_map<std::uint32_t, MotionDomainShader> domain_shaders;
  // The constant buffer slots each pixel shader declares, a bit per slot.
  std::unordered_map<std::uint32_t, std::uint16_t> pixel_constant_slots;
  // The register of each geometry shader's SV_Position output, which the mask drawn at a draw reads its depth from.
  std::unordered_map<std::uint32_t, std::uint32_t> geometry_position_registers;
};
static MotionShaders motion_shaders;

// The jitter of each player FViewInfo, from its renderer's constructor (game thread) to its destructor; the render thread
// reads it at InitViews.
static renodx::utils::data::ParallelFlatHashMap<std::uintptr_t, WrittenJitter, std::shared_mutex> view_info_jitters;
// A removed component's LocalToWorld as last shown, from its remove (render thread) to its next add (render thread) or its
// FinishDestroy (game thread).
static renodx::utils::data::ParallelFlatHashMap<std::uintptr_t, ProxyTransform, std::shared_mutex> removed_component_transforms;
static ResolveState resolve_state;

#ifndef NDEBUG
// This player render's slot of a scene info's record, emptied at its first use in the render. Throws std::bad_alloc.
static SceneInfoDraws& SceneInfoDrawsThisRender(std::uintptr_t scene_info) {
  const std::uint64_t frame = resolve_state.player_render;
  const std::size_t slot = frame & 1u;
  SceneInfoDraws& draws = resolve_state.scene_info_draws[scene_info];
  if (draws.frames[slot] != frame) {
    draws.frames[slot] = frame;
    draws.occlusion[slot] = OcclusionResult::NOT_TESTED;
    draws.recorded_passes[slot] = 0u;
    draws.unrecorded_passes[slot] = 0u;
    draws.unrecorded_reasons[slot] = 0u;
  }
  return draws;
}
#endif
// By ID3D11VertexShader, from the Set hook (render thread) until the shader is destroyed.
static renodx::utils::data::ParallelFlatHashMap<std::uintptr_t, InstancedTranslationParameter, std::shared_mutex> instanced_translation_parameters;
#ifndef NDEBUG
// Entries a Set marked conflicting, per log window.
static std::atomic<std::uint32_t> instanced_translation_conflicts = 0u;
#endif
// The vertex and index buffers the engine's RHI locked for writing, by D3D buffer, from any thread, until destroyed.
static renodx::utils::data::ParallelFlatHashMap<std::uintptr_t, EngineWrittenBuffer, std::shared_mutex> engine_written;
// The last identifier given to a record of engine_written.
static std::atomic<std::uint64_t> engine_written_lifetimes = 0u;

// Constant and vertex buffers the game destroyed, from whichever thread destroyed them, for the render thread to forget
// their uploads and replay copies before it next records or reads one.
struct DestroyedBuffers {
  std::shared_mutex mutex;
  std::vector<std::uint64_t> handles;
  std::atomic<bool> pending = false;
};
static DestroyedBuffers destroyed_buffers;

// Counts a skip in debug builds and names its first case per shader there. False, for the caller to return.
static bool CountSkip([[maybe_unused]] Skip skip, [[maybe_unused]] std::uint32_t shader) {
#ifndef NDEBUG
  const auto index = static_cast<std::size_t>(skip);
  ++resolve_state.skips[index];
  const SkipInfo& info = SKIP_INFO[index];
  if (info.logs_first && resolve_state.logged_skips.insert((static_cast<std::uint64_t>(index) << 32u) | shader).second) {
    // Formatted on the stack: the Debug library's strings allocate even when empty.
    std::array<char, 512> line = {};
    if (info.shader_stage != nullptr) {
      std::snprintf(line.data(), line.size(), "batmanac skip: %s 0x%08X: %s", info.shader_stage, static_cast<unsigned int>(shader), info.text);
    } else {
      std::snprintf(line.data(), line.size(), "batmanac skip: %s", info.text);
    }
    reshade::log::message(reshade::log::level::info, line.data());
  }
#endif
  return false;
}

static ShaderInjectData* shader_injection = nullptr;
static float aa_enabled = 0.f;
// The Anti-Aliasing setting's key: after a failure, its value applies again on the next device.
inline constexpr const char* AA_SETTING_KEY = "DLAA";
// False once DLSS turned out unable to run (not an NVIDIA GPU, or the host found no DLSS or its feature failed): the
// method is then FSR and the choice is hidden.
static bool dlss_available = true;
// True while anti-aliasing is on and the upscaler resolved at the previous player render. The camera jitter and the
// texture LOD bias only help then; while it starts, after a failure or with MSAA on, the unresolved jitter would shake
// the image and the bias would oversharpen it. The camera hook runs on the game thread and reads only this, not the settings.
static std::atomic<bool> aa_resolving = false;
// The thread that starts the engine's ticks, the render thread: the only one that touches resolve_state.
static std::atomic<DWORD> render_thread_id = 0u;
// resolve_state.player_render for the threads that cannot read it: the engine locks buffers on the game and loading
// threads too. An unlock reads it and publishes its version under the shared lock, so that no player render ends between
// the two.
struct SharedPlayerRender {
  std::shared_mutex mutex;
  std::uint64_t value = 0u;
};
static SharedPlayerRender shared_player_render;
#ifndef NDEBUG
// APEX Clothing's game-thread update writes poses into bone buffers the render thread draws from (Debug): the writes by
// palette array (bone buffer + 4), and this log window's writes with the last one's bones.
struct ApexOffThreadWrites {
  std::shared_mutex mutex;
  std::unordered_map<std::uintptr_t, std::uint32_t> writes;
  std::uint32_t window_writes = 0u;
  std::uint32_t last_first = 0u;
  std::uint32_t last_count = 0u;
};
static ApexOffThreadWrites apex_off_thread_writes;
#endif
// A vertex declaration's input as the declaration's constructor reads it, one element per value: equal layouts make equal
// declarations.
struct VertexLayout {
  std::uint32_t element_count = 0u;
  std::array<std::uint64_t, MAX_VERTEX_ELEMENTS> elements = {};
  bool operator==(const VertexLayout&) const = default;
};
struct VertexLayoutHash {
  std::size_t operator()(const VertexLayout& layout) const {
    std::uint64_t hash = Fnv1a(FNV1A_OFFSET_BASIS, layout.element_count);
    for (std::uint32_t element = 0u; element < layout.element_count; ++element) {
      hash = Fnv1a(hash, layout.elements[element]);
    }
    return static_cast<std::size_t>(hash);
  }
};
using RhiReferenceFunction = void(__thiscall*)(void*, std::uintptr_t);
#ifndef NDEBUG
struct SharedShaderStateCounts {
  std::uint32_t declarations_shared = 0u;
  std::uint32_t declarations_kept = 0u;
  std::uint32_t declarations_changed = 0u;
  std::uint32_t states_held = 0u;
  std::uint32_t states_ended = 0u;
};
#endif
// One vertex declaration kept per layout and handed out again, and each bound shader state built from one held until its
// vertex shader ends (the cache key names that object, which the state does not keep alive): new declarations every frame
// otherwise make the states miss the cache and create their input layouts again. Counts change on the render thread only.
struct SharedShaderStates {
  std::shared_mutex mutex;
  void* rhi = nullptr;
  RhiReferenceFunction add_state_reference = nullptr;
  RhiReferenceFunction add_declaration_reference = nullptr;
  RhiReferenceFunction release_state = nullptr;
  RhiReferenceFunction release_declaration = nullptr;
  std::unordered_map<VertexLayout, std::uintptr_t, VertexLayoutHash> declarations;
  // Every declaration holding a reference of the add-on's.
  std::unordered_set<std::uintptr_t> kept_declarations;
  std::unordered_map<std::uintptr_t, std::vector<std::uintptr_t>> held_states_by_vertex_shader;
  // Held states whose vertex shader ended, released on the render thread before the cache's next lookup.
  std::vector<std::uintptr_t> ended_states;
#ifndef NDEBUG
  std::unordered_map<std::uintptr_t, std::uint64_t> kept_contents;
  SharedShaderStateCounts window;
#endif
};
static SharedShaderStates shared_shader_states;
// An engine object's end seen on another thread than the render thread's records of it, with the player render then: the
// render thread's next player render erases the object's records made at or before that render; a later object at the
// address made the newer ones.
struct EndedObject {
  std::uintptr_t address = 0u;
  std::uint64_t render = 0u;
};
// Mesh emitter datas, built on the game thread and drawn on the render thread. Per pool (pooled mesh particles): the
// serial of each particle id's last slot add. Per emitter instance, from its first PreSpawn to its destructor: the serial
// of each slot's last PreSpawn, which names the particle the slot holds. Per emitter data, from its Init to its
// destructor: its emitter template, its instance's spawn serials per slot when it was built, and for one a pool update
// built, the pool and that update. The pools and emitter instances whose destructor ran, for the render thread's records
// of them.
struct MeshParticles {
  std::shared_mutex mutex;
  struct Pool {
    std::unordered_map<std::uint32_t, std::uint64_t> adds;
  };
  std::unordered_map<std::uintptr_t, Pool> pools;
  // Shared by pool updates and slot adds, so an add orders against every update; spawns take theirs from it too.
  std::uint64_t serial = 0u;
  std::unordered_map<std::uintptr_t, std::vector<std::uint64_t>> instance_spawns;
  struct EmitterData {
    std::uintptr_t emitter_template = 0u;
    std::uintptr_t emitter_instance = 0u;
    std::shared_ptr<const std::vector<std::uint64_t>> spawns;
    std::uintptr_t pool = 0u;
    std::shared_ptr<const PoolUpdate> update;
  };
  std::unordered_map<std::uintptr_t, EmitterData> emitter_datas;
  std::vector<EndedObject> ended_pools;
  std::vector<EndedObject> ended_instances;
#ifndef NDEBUG
  // Per log window: slot adds whose id a live slot of the pool held; updates that moved the pool's slots or count.
  std::uint32_t ids_added_while_live = 0u;
  std::uint32_t updates_moving_slots = 0u;
#endif
};
static MeshParticles mesh_particles;
// FMaterials, material render proxies, GPU-skin mesh objects and render resources whose end ran, on the game thread or a
// thread not read, for the render thread's records of them: materials' time reads, drawn material entries, and the
// hashed-key records listed under mesh objects and vertex factories.
struct EndedObjects {
  std::shared_mutex mutex;
  std::vector<EndedObject> materials;
  std::vector<EndedObject> material_proxies;
  std::vector<EndedObject> mesh_objects;
  std::vector<EndedObject> render_resources;
};
static EndedObjects ended_objects;
// The player's view state's views by frame parity (FamilyView), recorded at its views' first draw into the main depth each
// frame, for taking each frame's jitter out of the motion and for last frame's constants; a view of another view state, or
// of none, keeps no record. Written and read on the render thread; the view state's destructor erases its record on the
// game thread (or inline off it), after every render command that named it ran, so a record a draw reads is not erased
// under it.
struct ViewStateViews {
  std::shared_mutex mutex;
  std::unordered_map<std::uintptr_t, std::array<FamilyView, 2>> views;
#ifndef NDEBUG
  // Records erased at their view state's end, per log window.
  std::uint32_t ended = 0u;
#endif
};
static ViewStateViews view_state_views;
// Rope fills, made on the game thread, by the render data each built until a rebuild of it takes the record on the
// render thread or the render data ends; the serial of each address's last leaf, node or capsule free; the serial of each
// RRope component's last reverse, join or split. The serial orders fills, frees and restructures.
struct RopeFills {
  std::shared_mutex mutex;
  std::uint64_t serial = 0u;
  std::uint64_t player_render = 0u;
  std::unordered_map<std::uintptr_t, RopeFill> fills;
  std::unordered_map<std::uintptr_t, std::uint64_t> freed;
  std::unordered_map<std::uintptr_t, std::uint64_t> restructured;
#ifndef NDEBUG
  // Fills erased at their render data's end, per log window.
  std::uint32_t ended_fills = 0u;
#endif
};
static RopeFills rope_fills;
// NVSDK_NGX_DLSS_Hint_Render_Preset value: 0 default, 10 J, 11 K, 12 L, 13 M. K keeps thin geometry steady but averages
// away falling snow and animated lights; L keeps those and shimmers on railings and grates.
static float dlss_preset = 11.f;
// What the menu shows under the anti-aliasing settings: the upscaler the host runs and its version, or why anti-aliasing
// turned itself off.
struct UpscalerStatus {
  std::shared_mutex mutex;
  std::string text;
};
static UpscalerStatus upscaler_status;
// The player's Upscaler choice; where DLSS cannot run, FSR is used instead. A change makes a new texture generation.
static float upscaler = 0.f;
// FSR's RCAS pass (1 on) and its strength, 0 to 1.
static float fsr_sharpening = 1.f;
static float fsr_sharpness = 0.8f;

// Texture LOD bias of -1 for what the upscaler accumulates, DLSS's recommendation at native resolution. Each game sampler
// above D3D11_MIP_LOD_BIAS_MIN gets a biased twin at creation; the twin replaces it only in the engine's binds of material
// textures before the frame's resolve, so toggling anti-aliasing applies at once.
struct BiasedSamplers {
  std::shared_mutex mutex;
  // Game sampler -> its twin, referenced.
  std::unordered_map<std::uint64_t, ID3D11SamplerState*> twins;
};
static BiasedSamplers biased_samplers;

// The immediate context's pixel sampler slots the add-on bound with a twin: the twin (compared, not referenced) and the
// game sampler it stands for (referenced). A twin can be the same object as another game sampler, so only this record
// tells them apart. Render thread only.
struct TwinBinding {
  ID3D11SamplerState* twin = nullptr;
  ID3D11SamplerState* game_sampler = nullptr;
};
static std::array<TwinBinding, D3D11_COMMONSHADER_SAMPLER_SLOT_COUNT> twin_bindings;

// Names the render thread compares engine objects' names with, by index in the engine's name table: -1 until the game
// thread finds the name there.
constexpr std::array<const wchar_t*, 8> MATCHED_NAMES = {
    L"OBJ_DisplayCase_MuseumGlass_Crack_MASTER",
    L"OBJ_DisplayCase_MuseumGlass_Crack2Sided_MASTER",
    L"Weather_DistanceFieldFar",
    L"VFX_WeatherSystem",
    L"pp_BM2FrontEnd2",
    L"pp_BM2CharacterViewer",
    L"PostProcess",
    L"3D_FrontEnd",
};
static std::array<std::atomic<std::int32_t>, MATCHED_NAMES.size()> matched_name_indices = {-1, -1, -1, -1, -1, -1, -1, -1};
// The material objects whose textures keep the game's samplers: the museum display glass with wire mesh shows moire at a
// negative LOD bias.
constexpr std::array<std::size_t, 2> UNBIASED_MATERIAL_NAMES = {0u, 1u};
// The materials whose draws are held back and replayed at the upscaler's entry: the object's name, then its outers' up to
// the package, whose outer is none; PATH_END ends a shorter path.
constexpr std::size_t PATH_END = MATCHED_NAMES.size();
constexpr std::array<std::array<std::size_t, 3>, 3> HELD_BACK_MATERIAL_PATHS = {{
    {2u, 3u, PATH_END},
    {4u, 6u, 7u},
    {5u, 6u, 7u},
}};
// BatmanAC.exe's FName::Init(name, number, find type, split name), __thiscall on the FName (index, number), ret 10h. With
// FNAME_FIND, once the name table is initialized, it only walks the name hash, whose entries are pushed at a bucket's head
// and never removed, so it can run while another thread adds a name; a name not in the table gives index 0.
using NameInitFunction = void(__thiscall*)(std::int32_t*, const wchar_t*, std::int32_t, std::int32_t, std::int32_t);
static NameInitFunction name_init = nullptr;
constexpr std::int32_t FNAME_FIND = 0;
// The RHI's pixel shader texture bind (its vtable +0x168), __thiscall, 9 arguments (the sampler 4th, the texture 5th),
// ret 24h: PSSetShaderResources, then PSSetSamplers with the D3D11 sampler for the sampler's description, on every call.
using SetPixelTextureFunction = std::uintptr_t(__fastcall*)(void*, void*, void*, void*, void*, void*, void*, void*, void*, void*, void*);
static SetPixelTextureFunction set_pixel_texture_trampoline = nullptr;
constexpr std::size_t MAX_FORWARDING_PROXIES = 8u;

// The material objects behind a material render proxy, past its forwarding proxies: a material instance's parent and the
// instance, or a material and none; drawn is the instance or the material, instance_proxy the instance's resource. A chain
// of MAX_FORWARDING_PROXIES forwards gives none.
struct ProxyMaterialObjects {
  std::array<const void*, 2> objects = {};
  const void* drawn = nullptr;
  const void* instance_proxy = nullptr;
  bool forwards_exhausted = false;
};
static ProxyMaterialObjects MaterialObjectsOf(const void* proxy) {
  ProxyMaterialObjects material;
  std::size_t forwarded = 0u;
  for (; proxy != nullptr && forwarded < MAX_FORWARDING_PROXIES; ++forwarded) {
    const std::uintptr_t vtable_offset = EngineField<std::uintptr_t>(proxy, VTABLE_FIELD) - game_image;
    if (std::ranges::find(FORWARDING_PROXY_VTABLE_OFFSETS, vtable_offset) != FORWARDING_PROXY_VTABLE_OFFSETS.end()) {
      proxy = EngineField<const void*>(proxy, FORWARDED_PROXY_FIELD);
      continue;
    }
    if (std::ranges::find(INSTANCE_PROXY_VTABLE_OFFSETS, vtable_offset) != INSTANCE_PROXY_VTABLE_OFFSETS.end()) {
      material.objects = {EngineField<const void*>(proxy, INSTANCE_PROXY_PARENT_FIELD), EngineField<const void*>(proxy, INSTANCE_PROXY_INSTANCE_FIELD)};
      material.drawn = material.objects[1];
      material.instance_proxy = proxy;
    } else if (vtable_offset == MATERIAL_PROXY_VTABLE_OFFSET) {
      material.objects[0] = EngineField<const void*>(proxy, MATERIAL_PROXY_MATERIAL_FIELD);
      material.drawn = material.objects[0];
    }
    break;
  }
  material.forwards_exhausted = forwarded == MAX_FORWARDING_PROXIES;
  return material;
}

// A UMaterialInterface's render proxy (vtable +0x168), __thiscall with the selected and hovered flags a MaterialInstance
// resource passes from its +0xB8 and +0xBC for its parent (+0xAC).
using GetRenderProxyFunction = const void*(__thiscall*)(const void*, std::uint32_t, std::uint32_t);

// BatmanAC.exe's material render proxy GetMaterial (vtable slot 0), __thiscall without stack arguments: the pixel
// constant setup and the translucency DrawDynamicMesh call it for the FMaterial.
using GetMaterialFunction = const void*(__thiscall*)(const void*);

// Whether the trees of a uniform expression block's vectors (+0x0) and scalars (+0xC) hold a Time or RealTime
// expression, and a FlipBookTextureParameter expression.
struct EngineTimeReads {
  bool time = false;
  bool flip_book = false;
};

// What the engine's brackets make of a draw: an effect drawn again into the effect color, or held back and replayed at
// the upscaler's entry with the scene's camera (world space) or on the screen.
enum class EffectDraw : std::uint8_t {
  NONE,
  MASKED,
  HELD_BACK_WORLD,
  HELD_BACK_SCREEN,
};

// The translucency DrawDynamicMesh in progress on this thread: its return offset (0 outside one), for a held-back
// material how its draws are replayed, and whether a scene caller draws the museum glass of a primitive not moved this
// frame.
struct TranslucencyBracket {
  std::uint32_t return_offset = 0u;
  EffectDraw held_back = EffectDraw::NONE;
  bool museum_glass = false;
};
static thread_local TranslucencyBracket translucency_bracket;
// Inside the rain proxy's DrawDynamicElements, which draws through the RHI without DrawMesh.
static thread_local bool in_rain_function = false;
// The return offset of the DrawDenormalizedQuad call in progress on this thread, 0 outside one.
static thread_local std::uint32_t quad_return_offset = 0u;
// The vertices the CPU hands the RHI's DrawPrimitiveUP in progress on this thread, which the RHI copies into its ring
// buffer; null outside one.
struct PrimitiveUpVertices {
  const std::byte* data = nullptr;
  std::uint32_t stride = 0u;
};
static thread_local PrimitiveUpVertices primitive_up_vertices;

// The translucency DrawDynamicMesh(view, context, mesh element, back face, pre fog, scene info, hit proxy): cdecl, its
// context five dwords by value.
struct TranslucencyContext {
  std::array<std::uintptr_t, 5> words;
};
using TranslucencyDrawFunction = std::uint32_t(__cdecl*)(void*, TranslucencyContext, void*, std::uint32_t, std::uint32_t, void*, std::uint32_t);
static TranslucencyDrawFunction translucency_draw_trampoline = nullptr;
// The rain proxy's DrawDynamicElements: __thiscall with four stack arguments, ret 10h.
using RainRenderFunction = std::uintptr_t(__thiscall*)(void*, void*, void*, void*, void*);
static RainRenderFunction rain_render_trampoline = nullptr;
// The rope proxy's DrawDynamicElements (PDI, view, depth priority group, flags): __thiscall, ret 10h.
using RopeDrawFunction = void(__thiscall*)(void*, void*, void*, std::uint32_t, std::uint32_t);
static RopeDrawFunction rope_draw_trampoline = nullptr;
// DrawDenormalizedQuad: cdecl with thirteen dword arguments (its callers add 34h to esp).
using DrawQuadFunction = std::uintptr_t(__cdecl*)(std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t,
                                                   std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t);
static DrawQuadFunction draw_quad_trampoline = nullptr;
// The RHI's DrawPrimitiveUP(primitive type, primitive count, vertex data, vertex stride): __thiscall, ret 10h.
using DrawPrimitiveUpFunction = void(__thiscall*)(void*, std::uint32_t, std::uint32_t, const void*, std::uint32_t);
static DrawPrimitiveUpFunction draw_primitive_up_trampoline = nullptr;

// Per game input layout: its elements, then their copies for a velocity copy's last-frame inputs (PREV_ and the semantic,
// PREVIOUS_VERTEX_BUFFER_SLOT slots up). The names point into semantic_names.
static renodx::utils::data::ParallelFlatHashMap<std::uint64_t, std::vector<D3D11_INPUT_ELEMENT_DESC>, std::shared_mutex> input_layout_elements;
// The input layouts' semantic names and their PREV_ names, looked up by string view.
struct SemanticNames {
  struct Hash {
    using is_transparent = void;
    std::size_t operator()(std::string_view name) const { return std::hash<std::string_view>{}(name); }
  };
  std::shared_mutex mutex;
  std::unordered_map<std::string, std::string, Hash, std::equal_to<>> previous_names;
};
static SemanticNames semantic_names;
#ifndef NDEBUG
// 1 binds the game's samplers before the resolve too (their LOD), to tell bias shimmer from geometry aliasing.
static float texture_lod_bias_test = 0.f;
// 1 draws snow, rain and the menu dirt overlay where the game draws them instead of holding them back for the replay.
static float particle_replay_test = 0.f;
#endif

// Failures the upscaler keeps running through, with less: each message is logged once per session.
struct LoggedWarnings {
  std::shared_mutex mutex;
  std::unordered_set<std::string_view> messages;
};

// message: a string literal, remembered by its text.
// A hook left installed by a failed unhook can outlive the hooks that consume what it records.
static void LogUnhookFailure(std::string_view hook, const std::exception& error) {
  reshade::log::message(reshade::log::level::error, std::format("batmanac {} unhook failed: {}", hook, error.what()).c_str());
  assert(false && "unhook failed, see ReShade.log");
}

static void WarnOnce(std::string_view message, HRESULT result) {
  try {
    // Created by the first warning, where an allocation failure is caught.
    static LoggedWarnings logged_warnings;
    {
      const std::unique_lock lock(logged_warnings.mutex);
      if (logged_warnings.messages.contains(message)) return;
      logged_warnings.messages.insert(message);
    }
    reshade::log::message(reshade::log::level::warning,
                          std::format("batmanac upscaling: {} (0x{:08X})", message, static_cast<std::uint32_t>(result)).c_str());
    // Every warning is an API failure the add-on does not expect.
    assert(false && "unexpected failure, see ReShade.log");
  } catch (const std::bad_alloc&) {
    // No-op: out of memory the warning is dropped, so the caller's fallback still runs.
  }
}

}  // namespace batmanac::upscaling
