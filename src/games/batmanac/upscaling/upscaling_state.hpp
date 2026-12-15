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

// State shared by the upscaling passes: the views that the game thread queues for the render thread, the captured data
// of each moving draw, the frame's motion batches and the settings.
namespace batmanac::upscaling {

static std::atomic<std::uint64_t> rendering_thread_starts = 0u;

// The exe's base address, read when the engine hooks are installed. Call site offsets are relative to it.
static std::uintptr_t game_image = 0u;
static InitViewsFunction init_views_trampoline = nullptr;

// Counts the proxies in a view's post-process list (+0x16C0, count +0x16C4) that the post-process runner calls with
// depth priority group 1 and lighting only 0. [proxy + 4] holds the group in bits 0-2 and lighting only in bit 4.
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

// Set when the add-on has already issued the game's draw itself with the game's bound state, so the draw event skips
// it.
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


struct ResolveState {
  // Upscaler output targets.
  // - The composite's copy for soft particles (a render target).
  // - The debug view's output (HDR10, created only in builds with the debug views).
  // - The color that the listed effects add to the scene (a render target).
  // - The device depth of the nearest museum glass pane (a render target, 1 where none drew).
  std::array<ComputeTarget, 4> outputs = {};
  // Frame of the effects stored in outputs[2].
  std::uint64_t effect_color_frame = UINT64_MAX;
  // Frame of the glass depth stored in outputs[3].
  std::uint64_t glass_depth_frame = UINT64_MAX;
  // Scene alpha accumulated over the jittered frames. The composite writes it back over the scene's alpha. Each resolve
  // reads depth_history[history_index ^ 1] and writes depth_history[history_index].
  std::array<ComputeTarget, 2> depth_history = {};
  // Color input of each resolve, ping-ponged like depth_history. Created only in builds with the warp error debug view.
  std::array<ComputeTarget, 2> color_history = {};
  std::uint32_t history_index = 0u;
  // The debug view requires an HDR10 back buffer. Log any other format once.
  bool debug_view_format_logged = false;
  // Player render count at the last Present. A debug view is shown only at the first Present after its render.
  std::uint64_t presented_render = UINT64_MAX;
  // Whether the last resolve passed the upscaler motion without the camera's motion (a debug view).
  bool upscaler_got_tracked_motion = false;
  // Last frame whose composite also wrote outputs[0].
  std::uint64_t composite_output_frame = UINT64_MAX;
  std::uint32_t width = 0u;
  std::uint32_t height = 0u;
  reshade::api::pipeline_layout layout = {0};
  reshade::api::pipeline prepare_pipeline = {0};
  ID3D11VertexShader* composite_vertex_shader = nullptr;
  ID3D11PixelShader* composite_pixel_shader = nullptr;
  // The composite pixel shader's b0. [0] keeps the accumulated alpha in the particle snapshot. [1] uses
  // group_one_scene's alpha.
  std::array<ID3D11Buffer*, 2> composite_snapshot_alpha = {};
  // Scene depth and color of depth priority group 1, copied when the engine starts group 2 in a player render. Groups
  // 2-3 (x-ray, scan and thermal views) clear that depth and overwrite that alpha before the replay can depth-test and
  // fade against them.
  ID3D11Texture2D* group_one_depth = nullptr;
  // Views of group_one_depth, indexed by the Flags (read-only depth and stencil) of the recorded view each one
  // replaces.
  std::array<ID3D11DepthStencilView*, 4> group_one_depth_views = {};
  ID3D11Texture2D* group_one_scene = nullptr;
  ID3D11ShaderResourceView* group_one_scene_srv = nullptr;
  // The player render whose group 2 made the copies.
  std::uint64_t group_one_copy_render = UINT64_MAX;
  // Scene depth after groups 1-2, copied when group 3 begins in a player render that upscales at the group-6 call.
  // Group 3's depth pass clears the depth that the upscaler reads. The render number records which render made the
  // copy.
  ID3D11Texture2D* group_three_depth = nullptr;
  ID3D11ShaderResourceView* group_three_depth_srv = nullptr;
  std::uint64_t group_three_depth_render = UINT64_MAX;
  // The player render whose group 1 effect call contained a group-1 effect, so that call does not upscale. Upscaling
  // moves to the start of group 3, or to the group-6 call in a render without group 3.
  std::uint64_t group_three_upscale_render = UINT64_MAX;
  // View of the last resolve.
  ViewMatrices previous_view = {};
  // The player's view per view state: the latest record and the one before it.
  std::unordered_map<std::uintptr_t, std::array<PlayerView, 2>> player_views;
  // View state and view of the current player render, from its InitViews.
  std::uintptr_t player_view_state = 0u;
  std::uintptr_t player_view = 0u;
  // NDC jitter of the view in this player render and the previous one (x, y, previous x, previous y), bound to the
  // motion shaders' b12.
  ID3D11Buffer* jitter_buffer = nullptr;
  // Back buffer size at the last Present.
  float render_width = 0.f;
  float render_height = 0.f;
  // Number of player renders whose Render has returned, used as the frame index. Work that the render thread records
  // between two player renders carries the index of the next one.
  std::uint64_t player_render = 0u;
  std::uint64_t last_resolve_frame = UINT64_MAX;
  // Last frame that attempted a resolve. Each frame gets one attempt.
  std::uint64_t last_attempt_frame = UINT64_MAX;
  std::uint64_t last_logged_frame = 0u;
  // Diagnostics, logged once per 120 frames.
  //
  // Entries of the post-process runner's group-6 call in a player render.
  std::uint32_t runner_entries = 0u;
  std::uint32_t resolves = 0u;
  // Time the render thread waited for the host's answer, in milliseconds.
  double host_wait_milliseconds = 0.0;
  double host_wait_max_milliseconds = 0.0;
  std::uint32_t motion_draws = 0u;
  std::uint32_t motion_fallbacks = 0u;
  std::array<std::uint32_t, static_cast<std::size_t>(Skip::COUNT)> skips = {};
  // Skip and shader pairs whose first case is already in the debug log.
  std::unordered_set<std::uint64_t> logged_skips;
  std::uint32_t recorded_particle_draws = 0u;
  // Per-object motion of skinned draws, as previous minus current NDC. Cleared to CHARACTER_MOTION_UNKNOWN.
  ID3D11Texture2D* character_motion = nullptr;
  ID3D11RenderTargetView* character_motion_rtv = nullptr;
  ID3D11ShaderResourceView* character_motion_srv = nullptr;
  // Device depth of the moving draws in the end-of-frame batch, 0 elsewhere. It has its own target because their
  // materials write other data into the scene alpha.
  ID3D11Texture2D* character_depth = nullptr;
  ID3D11RenderTargetView* character_depth_rtv = nullptr;
  ID3D11ShaderResourceView* character_depth_srv = nullptr;
  ID3D11VertexShader* motion_vertex_shader = nullptr;
  ID3D11PixelShader* motion_pixel_shader = nullptr;
  ID3D11InputLayout* motion_input_layout = nullptr;
  // Clip positions streamed out only for the mask of draws that cache nothing. The buffers are reused every frame, and
  // the first mask_positions_used are taken this frame.
  std::vector<ID3D11Buffer*> mask_positions;
  std::size_t mask_positions_used = 0u;
  // This frame's non-tessellated draws with motion. They are rendered in one pass before the upscaler reads the motion
  // targets. Their objects are referenced.
  std::vector<MotionBatch> motion_batches;
  // View buffers of this frame and the previous frame, from the frame's first batched draw.
  ID3D11Buffer* batch_view = nullptr;
  ID3D11Buffer* batch_previous_view = nullptr;
  // A read-only view of the batch's depth. The motion pass only tests depth, and a writable view would unbind it
  // wherever the game reads it as a texture at that time. Reused while the depth and its view description stay the
  // same.
  ID3D11DepthStencilView* read_only_depth_view = nullptr;
  std::unordered_map<std::uint64_t, CapturedConstants> captured_constants;
  // Recorded constants of each primitive section, by PrimitiveKey.
  std::unordered_map<std::uint64_t, RecordedConstants> primitive_constants;
  // Keys of the hashed-key records (by HashedRecord) that contain each engine object, indexed by the object's kind and
  // address. Destroying the object erases those records.
  std::array<std::unordered_map<std::uint64_t, std::array<std::vector<std::uint64_t>, static_cast<std::size_t>(HashedRecord::COUNT)>>,
             static_cast<std::size_t>(KeyedObject::COUNT)>
      listed_keys;
  // Material values read by each scene info's draws in the vertex (0), hull (1) and domain (2) stages, by scene info.
  std::unordered_map<std::uintptr_t, std::vector<DrawnMaterialValues>> drawn_material_values;
  // By frame parity, the player render whose history records were dropped (material values, SetMesh values, slot 10
  // fills, sprite quads). The next render rebuilds nothing from that render's records.
  std::array<std::uint64_t, 2> lost_history_renders = {UINT64_MAX, UINT64_MAX};
  // Whether each FMaterial's stage expressions read the engine's time, by FMaterial.
  std::unordered_map<std::uintptr_t, MaterialTimeReads> material_time_reads;
  // Material SetMesh parameter values by scene info * 8 + parameter (MESH_PARAMETER_BYTES order) and frame parity.
  std::unordered_map<std::uint64_t, std::array<MeshParameterValue, 2>> mesh_parameter_values;
  // Each scene's wind-source list at the player renders, by scene and frame parity.
  std::unordered_map<std::uintptr_t, std::array<WindSourceList, 2>> wind_source_lists;
  // Interactive foliage values from before their first update after a player render, by proxy.
  std::unordered_map<std::uintptr_t, FoliageBeforeUpdate> foliage_before_updates;
  // Mesh builds of the rope proxies, by proxy.
  std::unordered_map<std::uintptr_t, RopeBuilds> rope_builds;
  // The player render before which the engine's add command added each scene info, by scene info.
  std::unordered_map<std::uintptr_t, std::uint64_t> added_scene_infos;
  // Number of rendering thread starts at the player renders, by frame parity.
  std::array<CountAtPlayerRender, 2> rendering_thread_starts;
  // By frame parity, the player render if it started resolving, otherwise UINT64_MAX. Transform updates were recorded
  // from that start up to the next player render.
  std::array<std::uint64_t, 2> resolving_renders = {UINT64_MAX, UINT64_MAX};
  // Times of the player renderer's view family at the player renders, by frame parity.
  std::array<TimesAtPlayerRender, 2> render_times;
  // Stage values evaluated this render at last render's times, by proxy * 4 + stage.
  std::unordered_map<std::uint64_t, LastTimesValues> last_times_values;
  // View origin of the LOD fade in the player's view at the player renders, by frame parity.
  std::array<ViewOriginAtPlayerRender, 2> lod_fade_origins;
  // Last render's LOD fade by view distance, recomputed this render, by scene info. This is the value that last
  // render's draws read.
  std::unordered_map<std::uintptr_t, float> last_render_lod_fades;
  // The engine's UnselectedMaterialColor at the player renders, by frame parity.
  std::array<ColorAtPlayerRender, 2> unselected_material_colors;
  // Slot 10 constants of each depth priority group's base pass fill, by group and frame parity.
  std::unordered_map<std::uint32_t, std::array<GroupConstants, 2>> group_constants;
  // Last frame's values of a tessellated draw's constant slots, by stage * 16 + slot. They are the draw's cached engine
  // bytes or are rebuilt from its material's history, and are uploaded before the draw that reads them.
  std::unordered_map<std::uint32_t, ID3D11Buffer*> previous_slot_constants;
  // Last render's slot 10 fill for a rebuilt draw's depth priority group, bound in the vertex and domain stages.
  ID3D11Buffer* previous_group_constants = nullptr;
  // Object constants (VS b7) with last frame's LocalToWorld rows, for a moved static mesh or tessellated draw without
  // its own cached last frame.
  ID3D11Buffer* previous_object_transform = nullptr;
  // GPU-skinned mesh objects that the engine updated this frame, by address, with the pose each had before the update.
  std::unordered_map<std::uintptr_t, ReplacedPose> replaced_poses;
  // Bone palette arrays rewritten this frame, by address, with the rows each held before the write.
  std::unordered_map<std::uintptr_t, ReplacedPalette> replaced_palettes;
  // Primitives the engine moved this frame, by scene info.
  std::unordered_map<std::uintptr_t, ProxyTransform> proxy_transforms;
  // By frame parity, the LocalToWorld each mesh particle was drawn with, keyed by its scene info, emitter and slot. A
  // slot's record holds one particle at a time.
  std::unordered_map<std::uint64_t, std::array<DrawnTransform, 2>> particle_transforms;
  // Last frame's bone palette for a skinned draw without its own cached last frame, uploaded before the draw that reads
  // it.
  ID3D11Buffer* previous_palette = nullptr;
  // Last frame's morph deltas for a skinned replay, rebuilt from the engine's inputs, and the source they were rebuilt
  // from.
  ID3D11Buffer* previous_morph_deltas = nullptr;
  MorphDeltasSource previous_morph_deltas_source;
  // Last frame's vertices of a rope draw, rebuilt from its proxy's previous build and uploaded before the replay that
  // reads them. The source identifies the draw they were uploaded for.
  ID3D11Buffer* previous_rope_vertices = nullptr;
  RopeVerticesSource previous_rope_vertices_source;
  // Resources for replaying a pool's instanced draw, uploaded before the replay that reads them.
  // - Last frame's records of its instances, bound in the instance slot.
  // - The VS slot of its shader's instanced translation parameter, with last frame's PreViewTranslation and ZOffset at
  //   the parameter's offset.
  ID3D11Buffer* previous_instances = nullptr;
  ID3D11Buffer* previous_translation_constants = nullptr;
  // Each Ocean draw by proxy * 2 + draw (0 for Waves, 1 for Skirt) and frame parity.
  // the Waves and Skirt motion vertex shaders.
  // vertex shaders.
  std::unordered_map<std::uint64_t, std::array<OceanDraw, 2>> ocean_draws;
  ID3D11Buffer* previous_ocean_constants = nullptr;
  ID3D11Buffer* ocean_grid_constants = nullptr;
  std::array<ID3D11VertexShader*, 2> ocean_motion_shaders = {};
  // Per pool, its last two player renders whose Render drew its instances (instanced path, valid data, instances).
  // Stores the update drawn by that render's first such Render and the emitter's ZOffset at that time. For a pool also
  // drawn the render before, stores this render's instances as that render drew them.
  struct DrawnPool {
    std::uint64_t frame = UINT64_MAX;
    std::shared_ptr<const PoolUpdate> update;
    float z_offset = 0.f;
    std::shared_ptr<const PoolLastFrame> last_frame;
  };
  std::unordered_map<std::uintptr_t, std::array<DrawnPool, 2>> drawn_pools;
  // Per CPU-instanced mesh emitter instance (RenderInstanced 0xA5D2C0), its last two player renders that reached a
  // replayed depth draw, with its instance snapshot and paired last frame.
  struct DrawnInstancedEmitter {
    std::uint64_t frame = UINT64_MAX;
    std::shared_ptr<const CpuInstancedSnapshot> snapshot;
    std::shared_ptr<const PoolLastFrame> last_frame;
  };
  std::unordered_map<std::uintptr_t, std::array<DrawnInstancedEmitter, 2>> drawn_instanced_emitters;
  // Depth-writing sprite draws of a player render, by frame parity.
  // - Each quad's four vertices, by particle (emitter instance, slot, the slot's spawn serial).
  // - Each emitter instance's VS b0.
  // A sprite draw's last-render quads and its instance's b0 are uploaded before the replay that reads them.
  struct DrawnSpriteQuads {
    std::uint64_t frame = UINT64_MAX;
    // A particle's quad as its first draw of the render wrote it. Ambiguous when a later fill wrote different bytes.
    struct Quad {
      std::array<std::byte, SPRITE_QUAD_BYTES> vertices = {};
      bool ambiguous = false;
    };
    std::unordered_map<std::uint64_t, Quad> quads;
    // VS b0 by emitter instance and vertex shader. Invalid when the render's draws read different values in the rows
    // the shader declares, or when recording a draw failed.
    struct Constants {
      std::vector<float> values;
      bool invalid = false;
    };
    std::unordered_map<std::uint64_t, Constants> constants;
  };
  std::array<DrawnSpriteQuads, 2> drawn_sprite_quads;
  ID3D11Buffer* previous_sprite_vertices = nullptr;
  ID3D11Buffer* previous_sprite_constants = nullptr;
  // The engine's RHI, set at device init. It holds the CPU copies of the constant buffers.
  void* shader_state_rhi = nullptr;
  // Depth that this frame's immediate masks and motion were tested against (referenced, taken from the frame's first).
  // Before the upscaler runs, a check clears them where later draws hid them.
  ID3D11DepthStencilView* checked_depth_view = nullptr;
  // Velocity input layouts by elements and shader. Each holds the game's elements and copies of them for last frame's
  // streams.
  std::unordered_map<std::uint64_t, ID3D11InputLayout*> velocity_input_layouts;
  // Velocity copies of a tessellated draw's vertex, hull and domain shaders, by the three shader hashes.
  std::unordered_map<std::uint64_t, VelocityPipeline> velocity_pipelines;
  // Copied bytes of engine-written vertex buffers, uploaded for replays. Keyed by the game's buffer until it is
  // destroyed.
  std::unordered_map<std::uint64_t, ReplayedStream> replayed_streams;
  // Last full upload of each constant buffer, by handle, until the buffer is destroyed.
  std::unordered_map<std::uint64_t, UploadedConstants> uploaded_constants;
  // Depth view last checked for static meshes this frame (compared only, holds no reference) and whether it is the main
  // one.
  ID3D11DepthStencilView* static_depth_view = nullptr;
  bool static_depth_view_main = false;
  std::uint64_t static_depth_frame = UINT64_MAX;
  // Full-resolution mask of skinned draws (characters, the cape), marked by drawing them a second time into it.
  ID3D11Texture2D* character_mask = nullptr;
  ID3D11RenderTargetView* character_mask_rtv = nullptr;
  ID3D11ShaderResourceView* character_mask_srv = nullptr;
  // Pixel shaders that draw the mask right after a game draw, indexed by the register of the game's SV_Position output
  // that supplies the depth.
  std::array<ID3D11PixelShader*, D3D11_VS_OUTPUT_REGISTER_COUNT> character_mask_shaders = {};
  std::bitset<D3D11_VS_OUTPUT_REGISTER_COUNT> character_mask_failures;
  // Pixel shaders that draw the glass depth right after a museum glass draw, indexed by the register of the game's
  // SV_Position output, and their MIN blend.
  std::array<ID3D11PixelShader*, D3D11_VS_OUTPUT_REGISTER_COUNT> glass_depth_shaders = {};
  std::bitset<D3D11_VS_OUTPUT_REGISTER_COUNT> glass_depth_failures;
  ID3D11BlendState* glass_depth_blend_state = nullptr;
  ID3D11PixelShader* batched_mask_shader = nullptr;
  ID3D11DepthStencilState* character_mask_depth_state = nullptr;
  // Writes a tessellated draw's motion from its velocity copies.
  ID3D11PixelShader* velocity_pixel_shader = nullptr;
  // Clears that motion where a later draw hid it. Drawn at the device depth that the motion wrote where that is farther
  // than the final depth.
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

// The scene color surface that the scene passes render to: its render target view (+0x00), shader resource view (+0x0C)
// and texture (+0x18).
struct SceneColorSurface {
  ID3D11RenderTargetView* rtv = nullptr;
  ID3D11ShaderResourceView* srv = nullptr;
  ID3D11Texture2D* texture = nullptr;
};

// Returns an empty surface until the engine has created the scene color surface.
[[nodiscard]] static SceneColorSurface ReadSceneColorSurface() {
  const auto* surface = reinterpret_cast<const void*>(EngineField<std::uintptr_t>(reinterpret_cast<const void*>(game_image + SCENE_COLOR_SURFACE_OFFSET), 0u));
  if (surface == nullptr) return {};
  return {.rtv = EngineField<ID3D11RenderTargetView*>(surface, SCENE_COLOR_SURFACE_RTV_FIELD),
          .srv = EngineField<ID3D11ShaderResourceView*>(surface, SCENE_COLOR_SURFACE_SRV_FIELD),
          .texture = EngineField<ID3D11Texture2D*>(surface, SCENE_COLOR_SURFACE_TEXTURE_FIELD)};
}

// The scene depth texture that the base passes render to, with the engine's shader resource view.
struct SceneDepthTexture {
  ID3D11Texture2D* texture = nullptr;
  ID3D11ShaderResourceView* srv = nullptr;
};

// Returns an empty texture when the engine created the depth surface without one.
[[nodiscard]] static SceneDepthTexture ReadSceneDepthTexture() {
  const auto* depth_texture = reinterpret_cast<const void*>(EngineField<std::uintptr_t>(reinterpret_cast<const void*>(game_image + SCENE_DEPTH_TEXTURE_OFFSET), 0u));
  if (depth_texture == nullptr) return {};
  return {.texture = EngineField<ID3D11Texture2D*>(depth_texture, SCENE_DEPTH_TEXTURE_FIELD),
          .srv = EngineField<ID3D11ShaderResourceView*>(depth_texture, SCENE_DEPTH_SRV_FIELD)};
}

// A vertex shader's bytecode. It is released once the first draw with motion creates the geometry shader that streams
// out the clip positions (null when that failed). A shader that feeds tessellation keeps its bytecode for its velocity
// copies.
struct MotionVertexShader {
  std::vector<std::uint8_t> code;
  ID3D11GeometryShader* stream_out_shader = nullptr;
  // Register of its SV_Position output, or UINT32_MAX for a shader that feeds tessellation.
  std::uint32_t position_register = UINT32_MAX;
  // Whether it declares vertex cb7, which holds the local-to-world rows of static meshes.
  bool reads_object_transform = false;
  // Constant buffer slots it declares, one bit per slot (b1 is the view), and the number of rows declared in each.
  std::uint16_t constant_slots = 0u;
  std::array<std::uint16_t, VERTEX_CONSTANT_SLOTS> constant_rows = {};
};

// Bytecode of the game's hull and domain shaders, for the velocity copies of the tessellated draws that use them.
struct MotionHullShader {
  std::vector<std::uint8_t> code;
  // Constant buffer slots it declares, one bit per slot, and the number of rows declared in each.
  std::uint16_t constant_slots = 0u;
  std::array<std::uint16_t, VERTEX_CONSTANT_SLOTS> constant_rows = {};
};

struct MotionDomainShader {
  std::vector<std::uint8_t> code;
  // Register of its SV_Position output, which reaches the pixel shader when no geometry shader is bound.
  std::uint32_t position_register = UINT32_MAX;
  // Constant buffer slots it declares, one bit per slot, and the number of rows declared in each.
  std::uint16_t constant_slots = 0u;
  std::array<std::uint16_t, VERTEX_CONSTANT_SLOTS> constant_rows = {};
};

// The game's shaders by bytecode CRC32.
struct MotionShaders {
  std::shared_mutex mutex;
  std::unordered_map<std::uint32_t, MotionVertexShader> vertex_shaders;
  std::unordered_map<std::uint32_t, MotionHullShader> hull_shaders;
  std::unordered_map<std::uint32_t, MotionDomainShader> domain_shaders;
  // Constant buffer slots that each pixel shader declares, one bit per slot.
  std::unordered_map<std::uint32_t, std::uint16_t> pixel_constant_slots;
  // Register of each geometry shader's SV_Position output. The immediate mask draw reads its depth from it.
  std::unordered_map<std::uint32_t, std::uint32_t> geometry_position_registers;
};
static MotionShaders motion_shaders;

// The jitter of each player FViewInfo, from its renderer's constructor (game thread) to its destructor. The render
// thread reads it at InitViews.
static renodx::utils::data::ParallelFlatHashMap<std::uintptr_t, WrittenJitter, std::shared_mutex> view_info_jitters;
// A removed component's LocalToWorld as last drawn. Kept from its remove (render thread) until its next add (render
// thread) or its FinishDestroy (game thread).
static renodx::utils::data::ParallelFlatHashMap<std::uintptr_t, ProxyTransform, std::shared_mutex> removed_component_transforms;
static ResolveState resolve_state;

// Keyed by ID3D11VertexShader, from the Set hook (render thread) until the shader is destroyed.
static renodx::utils::data::ParallelFlatHashMap<std::uintptr_t, InstancedTranslationParameter, std::shared_mutex> instanced_translation_parameters;
// Vertex and index buffers that the engine's RHI locked for writing on any thread, by D3D buffer, until destroyed.
static renodx::utils::data::ParallelFlatHashMap<std::uintptr_t, EngineWrittenBuffer, std::shared_mutex> engine_written;
// Last identifier assigned to a record of engine_written.
static std::atomic<std::uint64_t> engine_written_lifetimes = 0u;

// Constant and vertex buffers that the game destroyed on any thread. The render thread drops their uploads and replay
// copies before it next records or reads one.
struct DestroyedBuffers {
  std::shared_mutex mutex;
  std::vector<std::uint64_t> handles;
  std::atomic<bool> pending = false;
};
static DestroyedBuffers destroyed_buffers;

// Counts a skip in debug builds and logs its first case per shader. Always returns false, so the caller can return the
// result.
static bool CountSkip([[maybe_unused]] Skip skip, [[maybe_unused]] std::uint32_t shader) {
#ifndef NDEBUG
  const auto index = static_cast<std::size_t>(skip);
  ++resolve_state.skips[index];
  const SkipInfo& info = SKIP_INFO[index];
  if (info.logs_first && resolve_state.logged_skips.insert((static_cast<std::uint64_t>(index) << 32u) | shader).second) {
    // Format on the stack, since the Debug library's strings allocate even when empty.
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
// Config key of the Anti-Aliasing setting. After a failure, the saved value applies again on the next device.
inline constexpr const char* AA_SETTING_KEY = "DLAA";
// False once DLSS is known to be unavailable: not an NVIDIA GPU, or the host found no DLSS or its feature failed. The
// upscaler is then FSR and the choice is hidden.
static bool dlss_available = true;
// True while anti-aliasing is on and the upscaler resolved at the previous player render. Camera jitter and the texture
// LOD bias are applied only then. Without a resolve (startup, a failure or MSAA), the jitter would shake the image and
// the bias would oversharpen it.
// The camera hook runs on the game thread and reads only this flag, not the settings.
static std::atomic<bool> aa_resolving = false;
// Set once the engine's scene color or depth is multisampled (MSAA in the game's launcher), and kept until the device
// is destroyed. It forces anti-aliasing and the replacement ambient occlusion off regardless of the settings. The
// settings UI reads it too.
static std::atomic<bool> scene_multisampled = false;

// Disables anti-aliasing without changing its setting, which applies again on the next device. Checked at every
// detection, because a setting write that was parsed before the flag was set can store its value afterwards.
static void HoldOffForMultisampledScene() {
  if (aa_enabled != 0.f) {
    aa_enabled = 0.f;
    aa_resolving.store(false);
  }
  if (scene_multisampled.exchange(true)) return;
  reshade::log::message(reshade::log::level::info,
                        "batmanac: the scene is multisampled; anti-aliasing, CORTAO and GT-VBAO stay off until MSAA is off in the game's launcher");
}

// The render thread, which starts the engine ticks. Only this thread accesses resolve_state.
static std::atomic<DWORD> render_thread_id = 0u;
// Copy of resolve_state.player_render for threads that cannot read it, since the engine also locks buffers on the game
// and loading threads. An unlock reads it and publishes its version under the shared lock, so no player render can end
// between the two.
struct SharedPlayerRender {
  std::shared_mutex mutex;
  std::uint64_t value = 0u;
};
static SharedPlayerRender shared_player_render;
// A vertex declaration's input as the declaration's constructor reads it, one element per value. Equal layouts produce
// equal declarations.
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
// Caches one vertex declaration per layout and returns it for later requests. Creating new declarations every frame
// would make the bound shader states miss the cache and recreate their input layouts.
// Each bound shader state built from a cached declaration is held until its vertex shader is destroyed. The cache key
// contains that shader object, which the state does not keep alive. Reference counts change only on the render thread.
struct SharedShaderStates {
  std::shared_mutex mutex;
  void* rhi = nullptr;
  RhiReferenceFunction add_state_reference = nullptr;
  RhiReferenceFunction add_declaration_reference = nullptr;
  RhiReferenceFunction release_state = nullptr;
  RhiReferenceFunction release_declaration = nullptr;
  std::unordered_map<VertexLayout, std::uintptr_t, VertexLayoutHash> declarations;
  // Every declaration that the add-on holds a reference to.
  std::unordered_set<std::uintptr_t> kept_declarations;
  std::unordered_map<std::uintptr_t, std::vector<std::uintptr_t>> held_states_by_vertex_shader;
  // Held states whose vertex shader was destroyed. The render thread releases them before the next cache lookup.
  std::vector<std::uintptr_t> ended_states;
};
static SharedShaderStates shared_shader_states;
// Destruction of an engine object seen on a thread other than the render thread, with the player render at that time.
// The render thread's next player render erases the object's records made at or before that render. Newer records
// belong to a later object at the same address.
struct EndedObject {
  std::uintptr_t address = 0u;
  std::uint64_t render = 0u;
};
// Mesh emitter data, built on the game thread and drawn on the render thread.
// - Per pool (pooled mesh particles): the serial of each particle id's last slot add.
// - Per emitter instance, from its first PreSpawn to its destructor: the serial of each slot's last PreSpawn, which
//   identifies the particle in the slot.
// - Per emitter data, from its Init to its destructor: its emitter template and its instance's spawn serials per slot
//   at build time. Data built by a pool update also has the pool and that update.
// - The destroyed pools and emitter instances, so the render thread can erase their records.
struct MeshParticles {
  std::shared_mutex mutex;
  struct Pool {
    std::unordered_map<std::uint32_t, std::uint64_t> adds;
  };
  std::unordered_map<std::uintptr_t, Pool> pools;
  // Serial shared by pool updates, slot adds and spawns, so an add can be ordered against every update.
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
};
static MeshParticles mesh_particles;
// FMaterials, material render proxies, GPU-skin mesh objects and render resources that were destroyed on the game
// thread or an unidentified thread. The render thread then erases their records: material time reads, drawn material
// entries, and the hashed-key records listed under mesh objects and vertex factories.
struct EndedObjects {
  std::shared_mutex mutex;
  std::vector<EndedObject> materials;
  std::vector<EndedObject> material_proxies;
  std::vector<EndedObject> mesh_objects;
  std::vector<EndedObject> render_resources;
};
static EndedObjects ended_objects;
// Views of the player's view state by frame parity (FamilyView), recorded at each view's first draw into the main depth
// each frame. They are used to remove each frame's jitter from the motion and to supply last frame's constants. Views
// with another view state, or none, are not recorded.
// The render thread writes and reads them. The view state's destructor erases its record on the game thread (or inline
// when it runs elsewhere), after every render command that referenced it has run. A draw's record is therefore never
// erased while it is read.
struct ViewStateViews {
  std::shared_mutex mutex;
  std::unordered_map<std::uintptr_t, std::array<FamilyView, 2>> views;
  // Incremented under the lock before every insert or erase. A thread's last lookup stays valid while it is unchanged.
  std::atomic<std::uint64_t> generation = 0u;
};
static ViewStateViews view_state_views;
// Rope fills made on the game thread, by the render data each one built. The record stays until a rebuild on the render
// thread takes it or the render data is destroyed.
// Also the serials of the last leaf, node or capsule free at each address and of each RRope component's last reverse,
// join or split. The serial orders fills, frees and restructures.
struct RopeFills {
  std::shared_mutex mutex;
  std::uint64_t serial = 0u;
  std::uint64_t player_render = 0u;
  std::unordered_map<std::uintptr_t, RopeFill> fills;
  std::unordered_map<std::uintptr_t, std::uint64_t> freed;
  std::unordered_map<std::uintptr_t, std::uint64_t> restructured;
};
static RopeFills rope_fills;
// NVSDK_NGX_DLSS_Hint_Render_Preset value: 0 default, 10 J, 11 K, 12 L, 13 M. K keeps thin geometry stable but averages
// out falling snow and animated lights. L preserves those but shimmers on railings and grates.
static float dlss_preset = 11.f;
// Status shown in the menu under the anti-aliasing settings: the host's upscaler and version, or why anti-aliasing
// turned itself off.
struct UpscalerStatus {
  std::shared_mutex mutex;
  std::string text;
};
static UpscalerStatus upscaler_status;
// The player's Upscaler choice. FSR is used where DLSS cannot run. A change starts a new texture generation.
static float upscaler = 0.f;
// FSR's RCAS pass (1 for on) and its strength, 0 to 1.
static float fsr_sharpening = 1.f;
static float fsr_sharpness = 0.8f;

// Texture LOD bias of -1 for everything the upscaler accumulates, as DLSS recommends at native resolution. Each game
// sampler above D3D11_MIP_LOD_BIAS_MIN gets a biased twin at creation.
// The twin replaces it only in the engine's binds of material textures before the frame's resolve, so toggling
// anti-aliasing takes effect immediately.
struct BiasedSamplers {
  std::shared_mutex mutex;
  // Maps each game sampler to its twin (referenced).
  std::unordered_map<std::uint64_t, ID3D11SamplerState*> twins;
};
static BiasedSamplers biased_samplers;

// Pixel sampler slots of the immediate context where the add-on bound a twin. Stores the twin (compared, not
// referenced) and the game sampler it replaces (referenced).
// A twin can be the same object as another game sampler, so only this record distinguishes them. Render thread only.
struct TwinBinding {
  ID3D11SamplerState* twin = nullptr;
  ID3D11SamplerState* game_sampler = nullptr;
};
static std::array<TwinBinding, D3D11_COMMONSHADER_SAMPLER_SLOT_COUNT> twin_bindings;

// Names that the render thread compares engine objects' names with, as indices into the engine's name table. An index
// is -1 until the game thread finds the name there.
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
// Material objects whose textures keep the game's samplers. The museum display glass with wire mesh shows moire at a
// negative LOD bias.
constexpr std::array<std::size_t, 2> UNBIASED_MATERIAL_NAMES = {0u, 1u};
// Materials whose draws are held back and replayed when the upscaler runs. Each path holds the object's name, then its
// outers' names up to the package, whose outer is none. PATH_END ends a shorter path.
constexpr std::size_t PATH_END = MATCHED_NAMES.size();
constexpr std::array<std::array<std::size_t, 3>, 3> HELD_BACK_MATERIAL_PATHS = {{
    {2u, 3u, PATH_END},
    {4u, 6u, 7u},
    {5u, 6u, 7u},
}};
// BatmanAC.exe's FName::Init(name, number, find type, split name), __thiscall on the FName (index, number), ret 10h.
// With FNAME_FIND on an initialized name table, it only walks the name hash. Entries are pushed at a bucket's head and
// never removed, so it is safe while another thread adds a name. A name not in the table returns index 0.
using NameInitFunction = void(__thiscall*)(std::int32_t*, const wchar_t*, std::int32_t, std::int32_t, std::int32_t);
static NameInitFunction name_init = nullptr;
constexpr std::int32_t FNAME_FIND = 0;
// The RHI's pixel shader texture bind (vtable +0x168), __thiscall with 9 arguments (the sampler 4th, the texture 5th),
// ret 24h. Every call runs PSSetShaderResources, then PSSetSamplers with the D3D11 sampler for the sampler's
// description.
using SetPixelTextureFunction = std::uintptr_t(__fastcall*)(void*, void*, void*, void*, void*, void*, void*, void*, void*, void*, void*);
static SetPixelTextureFunction set_pixel_texture_trampoline = nullptr;
constexpr std::size_t MAX_FORWARDING_PROXIES = 8u;

// Material objects behind a material render proxy, after following its forwarding proxies: a material instance's parent
// and the instance, or a material and null. A chain longer than MAX_FORWARDING_PROXIES returns none.
// drawn is the instance or the material, and instance_proxy is the instance's resource.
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

// A UMaterialInterface's render proxy getter (vtable +0x168), __thiscall with the selected and hovered flags. A
// MaterialInstance resource passes them from its +0xB8 and +0xBC for its parent (+0xAC).
using GetRenderProxyFunction = const void*(__thiscall*)(const void*, std::uint32_t, std::uint32_t);

// BatmanAC.exe's material render proxy GetMaterial (vtable slot 0), __thiscall with no stack arguments. The pixel
// constant setup and the translucency DrawDynamicMesh call it to get the FMaterial.
using GetMaterialFunction = const void*(__thiscall*)(const void*);

// Whether a uniform expression block's vector (+0x0) and scalar (+0xC) trees contain a Time or RealTime expression, or
// a FlipBookTextureParameter expression.
struct EngineTimeReads {
  bool time = false;
  bool flip_book = false;
};

// How to handle a draw, based on the engine functions around it. An effect is either drawn again into the effect color,
// or held back and replayed when the upscaler runs. Replays use the scene's camera (world space) or draw directly to
// the screen.
enum class EffectDraw : std::uint8_t {
  NONE,
  MASKED,
  HELD_BACK_WORLD,
  HELD_BACK_SCREEN,
};

// The translucency DrawDynamicMesh running on this thread: its return offset (0 outside one), how to replay the draws
// of a held-back material, and whether a scene caller draws the museum glass of a primitive that did not move this
// frame.
struct TranslucencyBracket {
  std::uint32_t return_offset = 0u;
  EffectDraw held_back = EffectDraw::NONE;
  bool museum_glass = false;
};
static thread_local TranslucencyBracket translucency_bracket;
// Set inside the rain proxy's DrawDynamicElements, which draws through the RHI without DrawMesh.
static thread_local bool in_rain_function = false;
// Return offset of the DrawDenormalizedQuad call running on this thread, 0 outside one.
static thread_local std::uint32_t quad_return_offset = 0u;
// CPU vertices passed to the RHI's DrawPrimitiveUP running on this thread, null outside one. The RHI copies them into
// its ring buffer.
struct PrimitiveUpVertices {
  const std::byte* data = nullptr;
  std::uint32_t stride = 0u;
};
static thread_local PrimitiveUpVertices primitive_up_vertices;

// The translucency DrawDynamicMesh(view, context, mesh element, back face, pre fog, scene info, hit proxy). __cdecl,
// with the context passed by value as five dwords.
struct TranslucencyContext {
  std::array<std::uintptr_t, 5> words;
};
using TranslucencyDrawFunction = std::uint32_t(__cdecl*)(void*, TranslucencyContext, void*, std::uint32_t, std::uint32_t, void*, std::uint32_t);
static TranslucencyDrawFunction translucency_draw_trampoline = nullptr;
// The rain proxy's DrawDynamicElements, __thiscall with four stack arguments, ret 10h.
using RainRenderFunction = std::uintptr_t(__thiscall*)(void*, void*, void*, void*, void*);
static RainRenderFunction rain_render_trampoline = nullptr;
// The rope proxy's DrawDynamicElements(PDI, view, depth priority group, flags), __thiscall, ret 10h.
using RopeDrawFunction = void(__thiscall*)(void*, void*, void*, std::uint32_t, std::uint32_t);
static RopeDrawFunction rope_draw_trampoline = nullptr;
// DrawDenormalizedQuad, __cdecl with thirteen dword arguments (its callers add 34h to esp).
using DrawQuadFunction = std::uintptr_t(__cdecl*)(std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t,
                                                   std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t);
static DrawQuadFunction draw_quad_trampoline = nullptr;
// The RHI's DrawPrimitiveUP(primitive type, primitive count, vertex data, vertex stride), __thiscall, ret 10h.
using DrawPrimitiveUpFunction = void(__thiscall*)(void*, std::uint32_t, std::uint32_t, const void*, std::uint32_t);
static DrawPrimitiveUpFunction draw_primitive_up_trampoline = nullptr;

// Elements of each game input layout, followed by copies for a velocity copy's last-frame inputs. The copies use the
// PREV_ prefix and input slots offset by PREVIOUS_VERTEX_BUFFER_SLOT. The names point into semantic_names.
static renodx::utils::data::ParallelFlatHashMap<std::uint64_t, std::vector<D3D11_INPUT_ELEMENT_DESC>, std::shared_mutex> input_layout_elements;
// Semantic names of the input layouts and their PREV_ names, looked up by string view.
struct SemanticNames {
  struct Hash {
    using is_transparent = void;
    std::size_t operator()(std::string_view name) const { return std::hash<std::string_view>{}(name); }
  };
  std::shared_mutex mutex;
  std::unordered_map<std::string, std::string, Hash, std::equal_to<>> previous_names;
};
static SemanticNames semantic_names;

// Failures after which the upscaler keeps running with reduced functionality. Each message is logged once per session.
struct LoggedWarnings {
  std::shared_mutex mutex;
  std::unordered_set<std::string_view> messages;
};

// Logs a hook that failed to uninstall. It can outlive the hooks that consume what it records.
static void LogUnhookFailure(std::string_view hook, const std::exception& error) {
  // Logs a message once. It must be a string literal, since the set stores only a view of its text.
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
    // Every warning is an unexpected API failure.
    assert(false && "unexpected failure, see ReShade.log");
  } catch (const std::bad_alloc&) {
    // No-op: when out of memory, drop the warning so the caller's fallback still runs.
  }
}

}  // namespace batmanac::upscaling
