/*
 * Copyright (C) 2026 RenoDX contributors
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <d3d11.h>
#include <Windows.h>

#include <array>
#include <atomic>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <format>
#include <mutex>
#include <new>
#include <shared_mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <include/reshade.hpp>

#include "../../../utils/data.hpp"
#include "../shared.h"

// State the upscaling passes share: the views the game thread queues for the render thread and their pairing, each
// moving draw's captured data, the frame's motion batches and the settings.
namespace batmanac::upscaling {

// UE3 FMatrix: row-major, row vectors (clip = position * matrix).
struct Matrix4 {
  std::array<float, 16> m = {};
};

struct ViewMatrices {
  Matrix4 view_matrix = {};
  Matrix4 projection_matrix = {};
  // Where the jitter moved this view's image, in pixels (x right, y down).
  std::array<float, 2> jitter_pixels = {};
};

// The game thread builds views ahead of the render thread, so they queue up in CalcSceneView; ViewPairing tells which
// queued view the frame being drawn used.
struct ViewQueue {
  std::shared_mutex mutex;
  std::deque<ViewMatrices> pending_views;
  std::uint32_t jitter_index = 0u;
  float render_width = 0.f;
  float render_height = 0.f;
};

struct ComputeTarget {
  reshade::api::resource resource = {0};
  reshade::api::resource_view srv = {0};
  // The view passes write it through: one of uav and rtv.
  reshade::api::resource_view uav = {0};
  reshade::api::resource_view rtv = {0};
};

constexpr UINT VERTEX_CONSTANT_SLOTS = D3D11_COMMONSHADER_CONSTANT_BUFFER_API_SLOT_COUNT;
constexpr UINT CAPTURED_VERTEX_BUFFER_SLOTS = 4u;
// The hull shader slot where the copies of the game's hull shaders read the tessellation factors (unused by the game).
constexpr UINT TESSELLATION_FACTOR_SLOT = 127u;

// What a moving draw keeps for its motion. A tessellated draw keeps copies of its vertex shader constant buffers (bones,
// object transform, view) and dynamic vertex buffers from its last two frames, to replay last frame's shape; any other
// draw streams its clip positions into one of two buffers each frame, so last frame's stay in the other.
struct CapturedConstants {
  std::array<std::array<ID3D11Buffer*, VERTEX_CONSTANT_SLOTS>, 2> buffers = {};
  std::array<std::array<ID3D11Buffer*, CAPTURED_VERTEX_BUFFER_SLOTS>, 2> vertex_buffers = {};
  // The offsets and strides the copied vertex buffers were bound at: a ring buffer moves the mesh between frames.
  std::array<std::array<UINT, CAPTURED_VERTEX_BUFFER_SLOTS>, 2> vertex_offsets = {};
  std::array<std::array<UINT, CAPTURED_VERTEX_BUFFER_SLOTS>, 2> vertex_strides = {};
  // A tessellated draw's hull and domain shader constant buffers.
  std::array<std::array<ID3D11Buffer*, VERTEX_CONSTANT_SLOTS>, 2> hull_buffers = {};
  std::array<std::array<ID3D11Buffer*, VERTEX_CONSTANT_SLOTS>, 2> domain_buffers = {};
  std::uint32_t latest = 0u;
  // A tessellated draw's clip positions from its domain shader, this frame's then last frame's, tessellated alike; their
  // size in bytes, and the stream-out statistics that grow it when the positions did not fit.
  std::array<ID3D11Buffer*, 2> tessellated_positions = {};
  UINT tessellated_bytes = 0u;
  ID3D11Query* tessellated_statistics = nullptr;
  bool statistics_pending = false;
  // False once its statistics query failed: its positions keep their size.
  bool measures_positions = true;
  std::array<ID3D11Buffer*, 2> positions = {};
  // The buffer that holds the newest positions.
  std::uint32_t latest_positions = 0u;
  // Last frame the draw was seen, last frame its copies were taken, and the frame its positions are from.
  std::uint64_t frame = UINT64_MAX;
  std::uint64_t copied_frame = UINT64_MAX;
  std::uint64_t positions_frame = UINT64_MAX;
};

static void ReleaseCapturedConstants(CapturedConstants* captured) {
  auto release = [](auto* buffer_sets) {
    for (auto& buffer_set : *buffer_sets) {
      for (ID3D11Buffer*& buffer : buffer_set) {
        if (buffer != nullptr) {
          buffer->Release();
        }
        buffer = nullptr;
      }
    }
  };
  release(&captured->buffers);
  release(&captured->vertex_buffers);
  release(&captured->hull_buffers);
  release(&captured->domain_buffers);
  for (ID3D11Buffer*& buffer : captured->positions) {
    if (buffer != nullptr) {
      buffer->Release();
    }
    buffer = nullptr;
  }
  for (ID3D11Buffer*& buffer : captured->tessellated_positions) {
    if (buffer != nullptr) {
      buffer->Release();
    }
    buffer = nullptr;
  }
  if (captured->tessellated_statistics != nullptr) {
    captured->tessellated_statistics->Release();
    captured->tessellated_statistics = nullptr;
  }
}

// A non-tessellated draw's streamed-out clip positions: this frame's and last frame's.
struct MotionObject {
  ID3D11Buffer* current = nullptr;
  // Null for a draw without last frame's positions, which marks its mask and depth without motion.
  ID3D11Buffer* previous = nullptr;
};

// Draws with motion, or only a mask, that share a depth target, viewport and rasterizer state.
struct MotionBatch {
  ID3D11DepthStencilView* depth_view = nullptr;
  D3D11_VIEWPORT viewport = {};
  // The game's rasterizer state of the batch's draws without culling (the batch holds meshes of every cull mode): the
  // motion triangles must equal the depth those draws wrote, depth bias included.
  ID3D11RasterizerState* rasterizer_state = nullptr;
  D3D11_RASTERIZER_DESC rasterizer_desc = {};
  std::vector<MotionObject> objects;
};

// A static mesh as drawn: its local-to-world rotation rows, its translation in world space, an id that follows it across
// frames, the last frame it moved and the frame until which it takes the stream-out path.
struct StaticObject {
  std::array<float, 12> rotation = {};
  std::array<double, 3> translation = {};
  std::uint32_t id = 0u;
  std::uint64_t moved_frame = UINT64_MAX;
  std::uint64_t routed_until_frame = 0u;
  // Last frame's object already taken by a draw this frame.
  bool claimed = false;
};

// The frames of a vertex or index buffer's last two uploads.
struct BufferUploads {
  std::uint64_t last = UINT64_MAX;
  std::uint64_t earlier = UINT64_MAX;
};
// A buffer uploaded again within this many frames is rewritten by the CPU; one uploaded within it may come from a pool.
constexpr std::uint64_t REWRITE_WINDOW = 16u;

// The first four rows of a constant buffer as the CPU last uploaded them, and the frame of that upload.
struct ConstantRows {
  std::array<float, 16> rows = {};
  std::uint64_t frame = UINT64_MAX;
};

// Why a draw got no motion, mask or replay, or a frame no resolve: the game's own draw or scene stays.
enum class Skip : std::uint8_t {
  AFTER_UPSCALER,
  NOT_MOTION_SHADER,
  STATIC_SHADER,
  NO_DEPTH,
  OTHER_DEPTH,
  NO_TRANSFORM,
  NOT_MOVING,
  NO_DEPTH_WRITES,
  NO_OUTPUT,
  NO_STREAM_OUT,
  HISTORY_NOT_LAST_FRAME,
  HISTORY_VERTEX_COUNT,
  HISTORY_NO_VIEW_COPY,
  PARTICLE_AFTER_RESOLVE,
  PARTICLE_NO_RESOLVE,
  PARTICLE_PAUSE_MENU,
  PARTICLE_NOT_REPLAYED,
  PARTICLE_NOT_QUALIFYING,
  NO_UPSCALER_FRAME,
  NO_VIEW_YET,
  HOST_STARTING,
  COUNT,
};

// A skip's text for the debug log, the shader stage named with its first case (null: none), and whether that first case
// is logged (not for the skips nearly every draw takes).
struct SkipInfo {
  const char* text;
  const char* shader_stage;
  bool logs_first;
};

constexpr std::array<SkipInfo, static_cast<std::size_t>(Skip::COUNT)> SKIP_INFO = {{
    {.text = "motion: drawn after the fog or the upscaler, or with anti-aliasing off", .shader_stage = nullptr, .logs_first = false},
    {.text = "motion: not a moving mesh's vertex shader", .shader_stage = nullptr, .logs_first = false},
    {.text = "motion: a static mesh's shader reads no cb7 transform and does not animate", .shader_stage = "vertex shader", .logs_first = true},
    {.text = "motion: no depth target", .shader_stage = "vertex shader", .logs_first = true},
    {.text = "motion: not the main depth", .shader_stage = "vertex shader", .logs_first = true},
    {.text = "motion: no cb7 transform uploaded this frame", .shader_stage = "vertex shader", .logs_first = true},
    {.text = "motion: a static mesh not moving, or waiting for its second move", .shader_stage = "vertex shader", .logs_first = true},
    {.text = "motion: writes no depth (a decal)", .shader_stage = "vertex shader", .logs_first = true},
    {.text = "motion: a CPU-built mesh writes neither color nor depth", .shader_stage = "vertex shader", .logs_first = true},
    {.text = "motion: the vertex shader cannot stream out", .shader_stage = "vertex shader", .logs_first = true},
    {.text = "motion history: no positions from last frame", .shader_stage = "vertex shader", .logs_first = true},
    {.text = "motion history: the vertex count differs from last frame's", .shader_stage = "vertex shader", .logs_first = true},
    {.text = "motion history: no view buffer copy for both frames", .shader_stage = "vertex shader", .logs_first = true},
    {.text = "particle replay: drawn after this frame's resolve", .shader_stage = nullptr, .logs_first = false},
    {.text = "particle replay: last frame did not resolve, or the replay is off", .shader_stage = nullptr, .logs_first = false},
    {.text = "particle replay: pause menu", .shader_stage = nullptr, .logs_first = false},
    {.text = "particle replay: not a replayed pixel shader", .shader_stage = nullptr, .logs_first = false},
    {.text = "particle replay: no blending, writes depth, not the main scene target, or tessellated", .shader_stage = "pixel shader", .logs_first = true},
    {.text = "resolve: the upscaler returned no frame", .shader_stage = nullptr, .logs_first = true},
    {.text = "resolve: no camera view yet", .shader_stage = nullptr, .logs_first = true},
    {.text = "resolve: the host is still starting", .shader_stage = nullptr, .logs_first = true},
}};

// Render-thread state of the upscaling pass.
struct ResolveState {
  // The composite's copy for soft particles (a render target), and the debug view's output (HDR10, created only in builds
  // with the debug views).
  std::array<ComputeTarget, 2> outputs = {};
  // The scene alpha accumulated over the jittered frames, written back over the scene's alpha by the composite: each resolve
  // reads depth_history[history_index ^ 1] and writes depth_history[history_index].
  std::array<ComputeTarget, 2> depth_history = {};
  // The color input of each resolve, read and written like depth_history; created only in builds with the warp error
  // debug view.
  std::array<ComputeTarget, 2> color_history = {};
  std::uint32_t history_index = 0u;
  // The debug view needs an HDR10 back buffer; another format is logged once.
  bool debug_view_format_logged = false;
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
  // The first post pass's input, which the composite and the replayed particles draw into, and a view of it as a render
  // target, kept while the game hands the same texture.
  ID3D11Resource* post_input = nullptr;
  ID3D11RenderTargetView* post_input_rtv = nullptr;
  ViewMatrices previous_view = {};
  std::uint64_t frame_index = 0u;
  std::uint64_t last_resolve_frame = UINT64_MAX;
  // Last frame that took its view from the queue: one resolve attempt per frame.
  std::uint64_t last_attempt_frame = UINT64_MAX;
  // Last frame that drew the pause menu's filter over the scene.
  std::uint64_t last_pause_filter_frame = UINT64_MAX;
  // Last frame that drew the scene fog.
  std::uint64_t last_fog_frame = UINT64_MAX;
  std::uint64_t last_logged_frame = 0u;
  // Diagnostics, logged once per 120 frames.
  std::uint32_t pass_draws = 0u;
  std::uint32_t resolves = 0u;
  // The render thread waited for the host's answer, in milliseconds.
  double host_wait_milliseconds = 0.0;
  double host_wait_max_milliseconds = 0.0;
  std::uint32_t empty_queue_reuses = 0u;
  std::uint32_t scene_skips = 0u;
  std::size_t max_queue_size = 0u;
  std::size_t max_present_queue_size = 0u;
  std::uint32_t motion_draws = 0u;
  std::uint32_t motion_fallbacks = 0u;
  std::array<std::uint32_t, static_cast<std::size_t>(Skip::COUNT)> skips = {};
  // Skip and shader pairs whose first case the debug log already named.
  std::unordered_set<std::uint64_t> logged_skips;
  // Debug log: static meshes seen moved (and routed), how far, and CPU-built draws captured and with last frame's positions.
  std::uint32_t static_moves = 0u;
  std::uint32_t static_routes = 0u;
  double static_move_sum = 0.0;
  double static_move_max = 0.0;
  std::uint32_t cpu_built_captures = 0u;
  std::uint32_t cpu_built_with_history = 0u;
#ifndef NDEBUG
  // Debug log: stream-out statistics read for tessellated position buffers, and the smallest and largest share of a
  // buffer's bytes the tessellation needed.
  std::uint32_t tessellated_measures = 0u;
  double tessellated_fill_min = 0.0;
  double tessellated_fill_max = 0.0;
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
  // The view buffer (b1) of the main view by frame parity, for taking each frame's jitter out of the motion.
  std::array<ID3D11Buffer*, 2> view_copies = {};
  std::array<std::uint64_t, 2> view_copy_frames = {UINT64_MAX, UINT64_MAX};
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
  // How often each draw (vertex shader, buffers, range) was seen this frame: tells identical meshes apart.
  std::unordered_map<std::uint64_t, std::uint32_t> draw_occurrences;
  // Default-usage vertex and index buffers the CPU uploaded into within the window: cloth is rewritten every frame,
  // CPU-built meshes take their buffers from a pool in turn (and may reuse one unchanged); streamed geometry is uploaded
  // once.
  std::unordered_map<std::uint64_t, BufferUploads> buffer_uploads;
  std::unordered_map<std::uint64_t, ConstantRows> uploaded_constant_rows;
  // Static meshes drawn into the main depth by mesh (vertex shader, index buffer or a non-indexed mesh's first vertex
  // stream, and range), this frame and last frame.
  std::unordered_map<std::uint64_t, std::vector<StaticObject>> static_objects;
  std::unordered_map<std::uint64_t, std::vector<StaticObject>> previous_static_objects;
  std::uint32_t next_static_object_id = 0u;
  // The world-space camera of the view the frame being drawn uses, and that frame: static transforms are relative to it.
  std::array<double, 3> static_camera = {};
  std::uint64_t static_camera_frame = UINT64_MAX;
  // A view came from the queue: before it, an empty queue has no camera to reuse.
  bool view_received = false;
  // How far a static mesh may seem to move and still be the same object standing still, for that camera.
  double static_same_position = 0.0;
  // The depth view last checked for static meshes this frame (compared only, not held) and whether it is the main one.
  ID3D11DepthStencilView* static_depth_view = nullptr;
  bool static_depth_view_main = false;
  std::uint64_t static_depth_frame = UINT64_MAX;
  // Full-resolution mask of skinned draws (characters, the cape), marked by drawing them a second time into it.
  ID3D11Texture2D* character_mask = nullptr;
  ID3D11RenderTargetView* character_mask_rtv = nullptr;
  ID3D11ShaderResourceView* character_mask_srv = nullptr;
  ID3D11PixelShader* character_mask_shader = nullptr;
  ID3D11PixelShader* batched_mask_shader = nullptr;
  ID3D11DepthStencilState* character_mask_depth_state = nullptr;
  // The patch factors the game's hull shader computed for the tessellated draw in progress; its hull shader copies read
  // them, so that its positions of both frames come from one tessellation.
  ID3D11Texture2D* tessellation_factors = nullptr;
  ID3D11RenderTargetView* tessellation_factors_rtv = nullptr;
  ID3D11ShaderResourceView* tessellation_factors_srv = nullptr;
  ID3D11GeometryShader* factor_geometry_shader = nullptr;
  ID3D11PixelShader* factor_pixel_shader = nullptr;
};

struct UpscalingConstants {
  std::array<float, 16> view_to_previous_clip = {};
  std::array<float, 4> projection_terms = {};
  float character_mask_valid = 0.f;
  std::array<float, 2> jitter_pixels = {};
  float depth_history_valid = 0.f;
  std::array<float, 2> previous_jitter_pixels = {};
};

constexpr std::uint32_t SCENE_DEPTH_TO_VIEW_DISTANCE_PS = 0x4FC5495Eu;
// The full-screen vertex shader (screen position and view ray) of the fog blended over the whole scene, shared by all
// its pixel shader variants: the translucent draws follow it.
constexpr std::uint32_t SCENE_FOG_VS = 0x355E3384u;
// The pause menu's full-screen filter over the scene, drawn before the first post pass.
constexpr std::uint32_t PAUSE_FILTER_PS = 0xEC4BCE15u;

// A vertex shader's bytecode until its first draw with motion creates the geometry shader that streams out its clip
// positions (null when that failed).
struct MotionVertexShader {
  std::vector<std::uint8_t> code;
  ID3D11GeometryShader* stream_out_shader = nullptr;
  // Skins with the bone palette (characters and their cloth); the others move when the CPU rewrites their vertices or
  // their transform, or when their shader animates them over time.
  bool skinned = false;
  // Declares vertex cb7, where static meshes keep their local-to-world rows.
  bool reads_object_transform = false;
  // Runs sincos: animates its vertices over time in the shader (wind, growth).
  bool animates_vertices = false;
};

// A hull shader's copy whose join phase ends by loading the patch factors from the factor target (t127), as bytecode
// until its first draw with motion creates it (null when that failed); no bytecode when the shader does not fit.
struct MotionHullShader {
  std::vector<std::uint8_t> code;
  ID3D11HullShader* factor_hull_shader = nullptr;
};

// A domain shader's bytecode, for the geometry shader that streams out its clip positions, and the factor pass's domain
// shader built on its input signatures, until its first draw with motion creates both (null when that failed).
struct MotionDomainShader {
  std::vector<std::uint8_t> code;
  std::vector<std::uint8_t> factor_code;
  ID3D11GeometryShader* stream_out_shader = nullptr;
  ID3D11DomainShader* factor_domain_shader = nullptr;
  // Offsets a texture's coordinates by a material constant: a displacement that scrolls over time.
  bool scrolls_displacement = false;
};

// The game's shaders by bytecode CRC32.
struct MotionShaders {
  std::shared_mutex mutex;
  std::unordered_map<std::uint32_t, MotionVertexShader> vertex_shaders;
  std::unordered_map<std::uint32_t, MotionHullShader> hull_shaders;
  std::unordered_map<std::uint32_t, MotionDomainShader> domain_shaders;
};
static MotionShaders motion_shaders;

static ViewQueue view_queue;
static ResolveState resolve_state;

// Counts a skip in debug builds and names its first case per shader there. False, for the caller to return.
static bool CountSkip([[maybe_unused]] Skip skip, [[maybe_unused]] std::uint32_t shader) {
#ifndef NDEBUG
  const auto index = static_cast<std::size_t>(skip);
  ++resolve_state.skips[index];
  const SkipInfo& info = SKIP_INFO[index];
  if (info.logs_first && resolve_state.logged_skips.insert((static_cast<std::uint64_t>(index) << 32u) | shader).second) {
    reshade::log::message(reshade::log::level::info, (info.shader_stage != nullptr
                                                          ? std::format("batmanac skip: {} 0x{:08X}: {}", info.shader_stage, shader, info.text)
                                                          : std::format("batmanac skip: {}", info.text))
                                                         .c_str());
  }
#endif
  return false;
}

// Which queued view the GPU drew this frame: the game thread runs one or two views ahead and shifts after a hitch.
// The jitter the game rendered is read back from its view buffer (VS b1 of the frame's first draw into the main depth)
// two frames later and matched against the queued views' jitter, which tells the queue position to pair with from then
// on.
constexpr std::uint32_t VIEW_CANDIDATES = 3u;
struct ViewPairing {
  static constexpr std::uint32_t SLOTS = 4u;
  std::array<ID3D11Buffer*, SLOTS> staging = {};
  std::array<std::uint64_t, SLOTS> copied_frame = {UINT64_MAX, UINT64_MAX, UINT64_MAX, UINT64_MAX};
  // Jitter of the views at queue positions 0 (the oldest), 1 and 2 when the frame was resolved.
  std::array<std::array<std::array<float, 2>, VIEW_CANDIDATES>, SLOTS> candidate_jitter = {};
  std::array<std::uint32_t, SLOTS> candidate_count = {};
  std::array<std::uint32_t, SLOTS> used_position = {};
  std::array<bool, SLOTS> resolved = {};
  // Queue position paired with the frame being drawn.
  std::uint32_t position = 1u;
  // Diagnostics, logged once per 120 frames.
  std::uint32_t matches = 0u;
  std::uint32_t mismatches = 0u;
  std::uint32_t position_changes = 0u;
  std::uint32_t unread = 0u;
};
static ViewPairing view_pairing;
static ShaderInjectData* shader_injection = nullptr;
static float aa_enabled = 0.f;
// The Anti-Aliasing setting's key: after a failure, its value applies again on the next device.
inline constexpr const char* AA_SETTING_KEY = "DLAA";
// False once DLSS turned out unable to run (not an NVIDIA GPU, or the host found no DLSS or its feature failed): the
// method is then FSR and the choice is hidden.
static bool dlss_available = true;
// True while anti-aliasing is on and the upscaler resolved in the last two frames. The camera jitter and the texture LOD
// bias only help then; while it starts, after a failure or with MSAA on, the unresolved jitter would shake the image and
// the bias would oversharpen it. The camera hook runs on the game thread and reads only this, not the settings.
static std::atomic<bool> aa_resolving = false;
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
// Snow, rain and the main menu's dirt overlay are held back and replayed over the upscaler's output. Off when the replay
// target cannot be created.
static bool particle_replay = true;

// Texture LOD bias of -1 for what the upscaler accumulates, DLSS's recommendation at native resolution. Every mipmapped
// sampler gets a biased twin at creation, bound in its place before the frame's resolve, so toggling anti-aliasing applies
// at once.
struct BiasedSamplers {
  std::shared_mutex mutex;
  // Game sampler -> its twin, referenced.
  std::unordered_map<std::uint64_t, ID3D11SamplerState*> twins;
  // Twin -> its game sampler, unreferenced: the game keeps it alive until its destroy callback drops the pair.
  std::unordered_map<std::uint64_t, ID3D11SamplerState*> game_samplers;
};
static BiasedSamplers biased_samplers;

// Per game input layout and vertex buffer slot: the largest element end past a record's start; UINT_MAX (copy whole)
// when an element's size is unknown or its end does not fit in 32 bits.
static renodx::utils::data::ParallelFlatHashMap<std::uint64_t, std::array<UINT, D3D11_IA_VERTEX_INPUT_RESOURCE_SLOT_COUNT>, std::shared_mutex>
    input_layout_extents;
#ifndef NDEBUG
// 1 binds the game's samplers before the resolve too (its own LOD), to tell bias shimmer from geometry aliasing.
static float texture_lod_bias_test = 0.f;
#endif

// Failures the upscaler keeps running through, with less: each message is logged once per session.
struct LoggedWarnings {
  std::shared_mutex mutex;
  std::unordered_set<std::string_view> messages;
};

// message: a string literal, remembered by its text.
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
