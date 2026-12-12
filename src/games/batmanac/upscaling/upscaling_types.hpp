/*
 * Copyright (C) 2026 boostedwarr
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <d3d11.h>
#include <Windows.h>

#include <array>
#include <bitset>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <optional>
#include <shared_mutex>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include <include/reshade.hpp>

#include "../shared.h"
#include "./engine_offsets.hpp"

namespace batmanac::upscaling {

// FNV-1a over 64-bit values: the start of every add-on key the draws, pipelines and layouts are looked up by.
constexpr std::uint64_t FNV1A_OFFSET_BASIS = 14695981039346656037ull;

[[nodiscard]] constexpr std::uint64_t Fnv1a(std::uint64_t hash, std::uint64_t value) {
  return (hash ^ value) * 1099511628211ull;
}

constexpr std::array<float, 4> CLEAR_COLOR = {0.f, 0.f, 0.f, 0.f};
// The motion targets clear to unknown motion: no draw wrote a vector there.
constexpr std::array<float, 4> MOTION_CLEAR_COLOR = {CHARACTER_MOTION_UNKNOWN, CHARACTER_MOTION_UNKNOWN, 0.f, 0.f};

// BatmanAC.exe's InitViews, __thiscall on the renderer without stack arguments.
using InitViewsFunction = void(__thiscall*)(void*);

// UE3 FMatrix: row-major, row vectors (clip = position * matrix).
struct Matrix4 {
  std::array<float, 16> m = {};
};

struct ViewMatrices {
  Matrix4 view_matrix = {};
  // Without the jitter the add-on wrote.
  Matrix4 projection_matrix = {};
  // Where the jitter moved this view's image, in pixels (x right, y down).
  std::array<float, 2> jitter_pixels = {};
};

// The jitter the add-on wrote into a view's projection: in pixels of CalcSceneView's size, and the NDC offsets it added to
// the projection's [2][0] and [2][1]. It travels with the camera's ViewTarget.Target at that CalcSceneView (0 for none).
struct WrittenJitter {
  std::array<float, 2> pixels = {};
  std::array<float, 2> ndc = {};
  std::uintptr_t view_target = 0u;
};

// The player's view as InitViews left it in a player render.
struct PlayerView {
  std::uint64_t render = UINT64_MAX;
  ViewMatrices view = {};
  std::array<float, 2> jitter_ndc = {};
  // Whether the view's projection got a jitter sample.
  bool jittered = false;
  // FViewInfo +0x240: minus the view origin.
  std::array<float, 3> pre_view_translation = {};
  // The camera's ViewTarget.Target at the view's CalcSceneView; 0 for none or without a jitter record.
  std::uintptr_t view_target = 0u;
  // FViewInfo +0x1608 bit 0x10 after InitViews: the engine does not use last frame's results for this view. With the
  // ViewTarget of the view state's previous record, InitViews' instant-switch term is left out.
  bool engine_history_reset = false;
};

struct ComputeTarget {
  reshade::api::resource resource = {0};
  reshade::api::resource_view srv = {0};
  // The view passes write it through: one of uav and rtv.
  reshade::api::resource_view uav = {0};
  reshade::api::resource_view rtv = {0};
};

// Destroys the target's views and texture and empties it.
static void DestroyComputeTarget(reshade::api::device* device, ComputeTarget* target) {
  for (const reshade::api::resource_view view : {target->srv, target->uav, target->rtv}) {
    if (view.handle != 0u) {
      device->destroy_resource_view(view);
    }
  }
  if (target->resource.handle != 0u) {
    device->destroy_resource(target->resource);
  }
  *target = {};
}

// A game draw's arguments, to issue the same draw again: in place of the game's, or with other targets and shaders.
struct DrawArguments {
  bool indexed = false;
  // Index count of an indexed draw, vertex count otherwise.
  UINT count = 0u;
  UINT instance_count = 0u;
  // First index of an indexed draw, first vertex otherwise.
  UINT first = 0u;
  // Zero for a draw without indices.
  INT base_vertex = 0;
  UINT first_instance = 0u;
};

constexpr UINT VERTEX_CONSTANT_SLOTS = D3D11_COMMONSHADER_CONSTANT_BUFFER_API_SLOT_COUNT;
// The game's vertex streams a moving draw keeps; a tessellated draw's velocity copies read last frame's this many input
// slots past the game's.
constexpr UINT CAPTURED_VERTEX_BUFFER_SLOTS = 16u;
constexpr UINT PREVIOUS_VERTEX_BUFFER_SLOT = CAPTURED_VERTEX_BUFFER_SLOTS;
// Signature elements and input layout elements of last frame's registers in a velocity copy: this prefix and the game's
// semantic.
constexpr std::string_view VELOCITY_SEMANTIC_PREFIX = "PREV_";

// Where one constant buffer's kept values lie in a draw's kept constants (count 0: none).
struct KeptConstantRange {
  std::uint32_t offset = 0u;
  std::uint32_t count = 0u;
};

// The engine objects among a hashed-key record's key parts whose end erases the record: the scene info, the GPU-skin mesh
// object, the emitter instance (a CPU-instanced mesh emitter's or a sprite emitter's), the pool, the vertex factory and
// the index buffer (by its resource handle).
enum class KeyedObject : std::uint8_t {
  SCENE_INFO,
  MESH_OBJECT,
  EMITTER_INSTANCE,
  POOL,
  VERTEX_FACTORY,
  INDEX_BUFFER,
  COUNT,
};

// The record maps whose keys are hashes of their parts, in the order of a keyed object's lists.
enum class HashedRecord : std::uint8_t {
  CAPTURED_CONSTANTS,
  PRIMITIVE_CONSTANTS,
  PARTICLE_TRANSFORMS,
  COUNT,
};

// One engine object among a record's key parts (object 0: none).
struct KeyedObjectPart {
  KeyedObject kind = KeyedObject::COUNT;
  std::uint64_t object = 0u;
};

// What a moving draw keeps for its motion. A tessellated draw keeps the engine's bytes of its vertex, hull and domain
// shader constant buffers (bones, object transform, view) and its vertex buffer bindings from its last two frames, which
// its velocity copies read as last frame's; any other draw streams its clip positions into one of two buffers each frame,
// so last frame's stay in the other.
struct CapturedConstants {
  // The engine's bytes of each constant buffer the velocity copies read, back to back, with each one's range at stage
  // (vertex, hull, domain) * VERTEX_CONSTANT_SLOTS + slot (no ranges for a draw that is not tessellated), and whether a
  // read slot had none.
  std::array<std::vector<float>, 2> constants = {};
  std::array<std::vector<KeptConstantRange>, 2> constant_ranges = {};
  std::array<bool, 2> constants_without_engine_bytes = {};
  // The vertex buffers it bound (compared only, not held), the identifiers of their records (0: none), the versions it
  // drew and their offsets and strides: last frame's bytes of a stream are read at last frame's binding.
  std::array<std::array<std::uintptr_t, CAPTURED_VERTEX_BUFFER_SLOTS>, 2> vertex_streams = {};
  std::array<std::array<std::uint64_t, CAPTURED_VERTEX_BUFFER_SLOTS>, 2> vertex_stream_lifetimes = {};
  std::array<std::array<std::uint64_t, CAPTURED_VERTEX_BUFFER_SLOTS>, 2> vertex_stream_versions = {};
  std::array<std::array<UINT, CAPTURED_VERTEX_BUFFER_SLOTS>, 2> vertex_offsets = {};
  std::array<std::array<UINT, CAPTURED_VERTEX_BUFFER_SLOTS>, 2> vertex_strides = {};
  // The record identifier of the index buffer it drew through (0: none), and its input layout (compared only), whose
  // elements its velocity copies read last frame's streams with.
  std::array<std::uint64_t, 2> index_lifetimes = {};
  std::array<std::uintptr_t, 2> input_layouts = {};
  std::uint32_t latest = 0u;
  std::array<ID3D11Buffer*, 2> positions = {};
  // The buffer that holds the newest positions.
  std::uint32_t latest_positions = 0u;
  // Last frame the draw was seen, last frame its constants were kept, and the frame its positions are from.
  std::uint64_t frame = UINT64_MAX;
  std::uint64_t copied_frame = UINT64_MAX;
  std::uint64_t positions_frame = UINT64_MAX;
  // The record identifier of the index buffer its positions were streamed out through (0: none).
  std::uint64_t positions_index_lifetime = 0u;
  // The engine objects its key names: the scene info, the mesh object, the instanced owner, the vertex factory and the
  // index buffer.
  std::array<KeyedObjectPart, 5> listed_under = {};
};

// The velocity copies of a tessellated draw's vertex, hull and domain shaders, which also evaluate last frame's shape
// (null when the shaders do not fit or a copy failed); the slot where each copy reads last frame's copy of each constant
// buffer its game shader reads (NO_SLOT for the others); and the vertex shader copy's bytecode, for its input layouts.
struct VelocityPipeline {
  static constexpr std::uint8_t NO_SLOT = 0xFFu;
  ID3D11VertexShader* vertex_shader = nullptr;
  ID3D11HullShader* hull_shader = nullptr;
  ID3D11DomainShader* domain_shader = nullptr;
  std::array<std::array<std::uint8_t, VERTEX_CONSTANT_SLOTS>, 3> previous_slots = {};
  std::vector<std::uint8_t> vertex_code;
};

#ifndef NDEBUG
// Debug log: why a tessellated draw had no last frame: not drawn last frame, drawn without copies, a vertex stream the
// CPU rewrote without last frame's copy, no view copy of both frames.
enum class HistoryMiss : std::uint8_t {
  NOT_DRAWN,
  NO_COPIES,
  REWRITTEN_STREAM,
  NO_VIEWS,
  NO_ENGINE_CONSTANTS,
  COUNT,
};

// Debug log: the tessellated draws of one shader combination that reached capture, why they count as moving, how many
// drew their motion, and their largest patch count.
struct TessellatedDrawLog {
  std::uint32_t vertex_shader = 0u;
  std::uint32_t hull_shader = 0u;
  std::uint32_t domain_shader = 0u;
  std::uint32_t pixel_shader = 0u;
  const char* moves = "";
  std::uint32_t captures = 0u;
  std::uint32_t with_motion = 0u;
  UINT max_patches = 0u;
  // The vertex counts of its non-indexed draws ([0]) and the index counts of its indexed ones ([1]): a mesh drawn at
  // several levels of detail has one per level.
  std::array<std::vector<UINT>, 2> draw_counts;
};
#endif

// A non-tessellated draw's streamed-out clip positions: this frame's and last frame's.
struct MotionObject {
  ID3D11Buffer* current = nullptr;
  // Null for a draw without last frame's positions, which marks its mask and depth without motion.
  ID3D11Buffer* previous = nullptr;
#ifndef NDEBUG
  std::uint32_t vertex_shader = 0u;
#endif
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

// A skeletal mesh bone as the engine keeps it: rotation quaternion, then translation with the scale in w.
struct BoneTransform {
  std::array<float, 4> rotation = {};
  std::array<float, 4> translation_scale = {};
};

// The morph targets and weights a GPU-skin mesh object's morph delta rebuild last read, in its order.
struct MorphInputs {
  std::vector<std::pair<std::uintptr_t, float>> targets;
};

// What the previous morph deltas were rebuilt from: the player render, mesh object and level of detail, and the morph
// inputs drawn last frame (null: no morphs) and this frame.
struct MorphDeltasSource {
  std::uint64_t frame = UINT64_MAX;
  std::uintptr_t mesh_object = 0u;
  std::int32_t lod = -1;
  std::shared_ptr<const MorphInputs> drawn;
  std::shared_ptr<const MorphInputs> current;
  bool operator==(const MorphDeltasSource&) const = default;
};

// The pose a GPU-skinned mesh object showed until the engine's first update of it this frame: its bones (none before
// its first update), which of them its level of detail's bone list wrote (the others hold stale values), and whether it
// drew with morph target deltas, with the inputs of the rebuild that made them (null when not seen).
struct ReplacedPose {
  std::vector<BoneTransform> bones;
  std::vector<bool> lod_bones;
  bool morphing = false;
  std::shared_ptr<const MorphInputs> morph_inputs;
  std::uint64_t morph_lifetime = 0u;
  std::uint64_t morph_version = 0u;
  std::uint64_t frame = UINT64_MAX;
};

// The rows a bone palette array of the engine (3x4 rows per bone at +0, their count at +4) held until its owner's first
// write of it this frame: the explosive gel's GPU-skin vertex factories and UE3's APEX bone buffers rewrite theirs in place.
struct ReplacedPalette {
  std::vector<std::array<float, 12>> rows;
  std::uint64_t frame = UINT64_MAX;
};

// The per-view constant buffers of the tessellated stages that the engine's view setup writes, which it binds whole:
// (stage, 1 hull or 2 domain; slot).
constexpr std::array<std::pair<std::size_t, UINT>, 2> PER_VIEW_STAGE_SLOTS = {{{1u, 4u}, {2u, 5u}}};

// A view family's view buffers in one frame, each kept in an add-on buffer with its frame: its view's VS b1 (the motion
// reads its view-projection rows, replays the whole buffer) with that view's PreViewTranslation, and the tessellated
// stages' per-view buffers (PER_VIEW_STAGE_SLOTS). With the engine hooks they are the values the engine's view setup
// wrote for the family's first draw into the main depth; without them, the family-0 view is the engine's upload of a
// draw's VS b1 (else DS b5, whose view-projection rows are the same) with a player view's jitter, and has no
// translation or stage buffers.
struct FamilyView {
  std::uint64_t frame = UINT64_MAX;
  std::array<float, 3> translation = {};
  ID3D11Buffer* view = nullptr;
  std::array<std::uint64_t, PER_VIEW_STAGE_SLOTS.size()> stage_frames = {UINT64_MAX, UINT64_MAX};
  std::array<ID3D11Buffer*, PER_VIEW_STAGE_SLOTS.size()> stage_views = {};
#ifndef NDEBUG
  // The buffers' values, for the rebuild check.
  std::vector<float> view_values;
  std::array<std::vector<float>, PER_VIEW_STAGE_SLOTS.size()> stage_values;
#endif
};

// A material render proxy's expression cache values for one shader stage as one material Set uploaded them in a player
// render: packed scalars and vectors, four floats per element, as the stage's binding entries read them.
struct MaterialValues {
  std::uint64_t frame = UINT64_MAX;
  // The shader map the proxy resolved to at the Set, whose binding entries index the values.
  std::uintptr_t shader_map = 0u;
  std::vector<float> scalars;
  std::vector<float> vectors;
};

// An Ocean draw (Waves or Skirt) as a player render drew it: its vertex shader's b0 as the engine's RHI held it at the
// draw (what SetParameters set) and the PreViewTranslation of the view SetParameters took.
struct OceanDraw {
  std::uint64_t frame = UINT64_MAX;
  std::array<float, 3> translation = {};
  std::vector<float> constants;
};

// What an Ocean draw in the player render drew into the character targets: its motion, the mask without last render's
// draw of it, or nothing: no character targets of its depth's size, not the engine's b0 and view buffer, or no add-on
// resources.
enum class OceanMotion : std::uint8_t {
  DRAWN,
  MASKED,
  NO_TARGETS,
  NO_ENGINE_CONSTANTS,
  NO_RESOURCES,
  COUNT,
};

// Whether the vertex (0), hull (1) and domain (2) uniform expression blocks of a material's shader map hold a Time or
// RealTime expression, and a FlipBookTextureParameter, read from that shader map and those blocks' vector and scalar
// arrays: a material at a reused address with other arrays is read again.
struct MaterialTimeReads {
  std::uint64_t frame = UINT64_MAX;
  // The writer stamps of the FMaterial and its shader map at the walk, and the player render of the walk: a stamp since,
  // or one of the walk's render, takes a new walk (a shader map freed and allocated again at the same address).
  std::array<std::uint64_t, 2> stamps = {UINT64_MAX, UINT64_MAX};
  std::uint64_t walk_frame = 0u;
  const void* shader_map = nullptr;
  std::array<const void*, 6> arrays = {};
  std::array<bool, 3> reads_time = {};
  std::array<bool, 3> reads_flip_book = {};
};

// A material SetMesh parameter's value as a player render's SetMesh calls of a scene info wrote it into the stages' RHI
// copies (at most 16 bytes).
struct MeshParameterValue {
  std::uint64_t frame = UINT64_MAX;
  // The render's first write, and how many of its leading bytes every later write of the render agreed with.
  std::array<float, 4> values = {};
  std::uint16_t agreed_bytes = 0u;
  // The mesh element every write of the render was for (0: writes for several elements).
  std::uintptr_t mesh = 0u;
};

// A scene's wind-source list at a player render: each source's address and its 0x30 bytes, in the list's order.
struct WindSourceList {
  std::uint64_t frame = UINT64_MAX;
  std::vector<std::byte> bytes;
};

// An interactive foliage proxy's impulse (3 floats) and rotation (4 floats) as they were before its first update command
// after a player render, and the player render the command ran before.
struct FoliageBeforeUpdate {
  std::uint64_t frame = UINT64_MAX;
  std::array<float, 7> values = {};
};

// An engine event count read at the start of a player render.
struct CountAtPlayerRender {
  std::uint64_t frame = UINT64_MAX;
  std::uint64_t count = 0u;
};

// An engine color's bytes read at the start of a player render.
struct ColorAtPlayerRender {
  std::uint64_t frame = UINT64_MAX;
  std::array<std::uint32_t, 4> color = {};
};

// The player renderer's view family world time and real time (their bits) at the start of a player render.
struct TimesAtPlayerRender {
  std::uint64_t frame = UINT64_MAX;
  std::array<std::uint32_t, 2> times = {};
};

// The view origin the LOD fade of a player render's material SetMesh calls in the player's view read, kept at the first.
struct ViewOriginAtPlayerRender {
  std::uint64_t frame = UINT64_MAX;
  std::array<float, 3> origin = {};
};

// The rope class whose fill recorded a render data's point keys: RRope's leaf tree, RSimpleRope's node array and its
// spooled replacement, RRope2's simple, sphere and capsule chains and base anchors, an RRope2 refresh whose points come
// from its end connections alone, one that carried last refresh's points (no physics updater), one an unhooked calculation
// wrote; NONE without a fill record.
enum class RopeClass : std::uint8_t {
  NONE,
  LEAF_TREE,
  NODE_ARRAY,
  SPOOLED_NODE_ARRAY,
  SIMPLE_CHAIN,
  SPHERE_CHAIN,
  CAPSULE_CHAIN,
  BASE_ANCHORS,
  CONNECTIONS_ONLY,
  CARRIED_POINTS,
  UNHOOKED_CALCULATION,
  COUNT,
};

// Why a player-view rope draw of a build its proxy did not draw last render keeps the mask: a point key the previous
// build lacks; points not mapped (no fill record, a capsule chain, carried or unhooked RRope2 points, ends that share one
// point, spooled or refreshed points the hooks could not name); a leaf tree reversed, joined or split since its previous fill; a key freed since the previous build's fill;
// last render drew no previous build of the proxy; an interpolated ring between points not consecutive in the previous
// build; another reason.
enum class RopeRebuildMiss : std::uint8_t {
  NEW_KEY,
  UNMAPPED,
  RESTRUCTURED,
  FREED_KEY,
  NO_PREVIOUS_BUILD,
  SKIPPED_SEGMENT,
  OTHER,
  COUNT,
};

// A render point as its fill read it: a leaf's end, a node, the end attached to an attach component, a base physics'
// anchor, or an RRope2 end connection's point (on the render updater) appended, written over the end point, or one of the
// two of a rope from the connections alone. A render offset may have moved it; the spooled effect's second copy of a
// one-point rope is tagged; a spooled sub-point between the segment's first point and this one carries the bits of the
// segment's step and its t (step bits 0: not a sub-point).
struct RopePointKey {
  enum class Point : std::uint8_t {
    LEAF_END_1,
    LEAF_END_2,
    NODE,
    ATTACHED_END_1,
    ATTACHED_END_2,
    ANCHOR_1,
    ANCHOR_2,
    CONNECTION_APPENDED_1,
    CONNECTION_APPENDED_2,
    CONNECTION_OVERWRITTEN_1,
    CONNECTION_OVERWRITTEN_2,
    CONNECTION_ONLY_1,
    CONNECTION_ONLY_2,
  };
  std::uintptr_t object = 0u;
  Point point = Point::NODE;
  bool offset_moved = false;
  bool spooled_end_copy = false;
  std::uintptr_t segment_start_object = 0u;
  Point segment_start_point = Point::NODE;
  std::uint32_t step_bits = 0u;
  std::uint32_t t_bits = 0u;
  bool operator==(const RopePointKey&) const = default;
};

// A fill's record of the render data it built: its serial (shared with frees and restructures), the player render it ran
// in, a leaf tree fill's component and that component's latest restructure serial at the fill (0: none), its class, the
// miss of a fill whose points are not mapped, and one key per render point.
struct RopeFill {
  std::uint64_t serial = 0u;
  std::uint64_t render = 0u;
  std::uintptr_t leaf_tree_component = 0u;
  std::uint64_t restructure = 0u;
  RopeClass rope_class = RopeClass::NONE;
  std::optional<RopeRebuildMiss> miss;
  std::vector<RopePointKey> keys;
};

// A ring a rope rebuild appended to its mesh builder: at a point, or interpolated between point - 1 and point at t; the
// rotation and position it was made from; its vertices in the builder.
struct RopeRing {
  bool interpolated = false;
  std::uint32_t point = 0u;
  float t = 0.0f;
  std::array<float, 4> rotation = {};
  std::array<float, 3> position = {};
  std::uint32_t first_vertex = 0u;
  std::uint32_t vertex_count = 0u;
};

// A rope proxy's build: the proxy's interpolation scale and its render data's points at the rebuild, its fill's record,
// the rings its rebuild made (and how many were at a point), each point's index in the previous build, the miss that keeps
// its draws without last frame's shape, and the mesh builder's vertices at last frame's positions once a draw computed
// them.
struct RopeBuild {
  std::uint64_t build = UINT64_MAX;
  float interpolation_scale = 0.0f;
  std::vector<std::array<float, 4>> rotations;
  std::vector<std::array<float, 3>> positions;
  std::optional<RopeFill> fill;
  std::vector<RopeRing> rings;
  std::uint32_t point_rings = 0u;
  std::vector<std::uint32_t> previous_points;
  std::optional<RopeRebuildMiss> miss;
  std::vector<std::byte> last_frame_vertices;
};

// A rope proxy's mesh builds: its build, raised at each of its draw calls that rebuilds its mesh builder, by frame
// parity the build its draw calls in the player's view drew in a player render (mixed: more than one), and its last two
// builds by build parity.
struct RopeBuilds {
  struct DrawnBuild {
    std::uint64_t frame = UINT64_MAX;
    std::uint64_t build = 0u;
    bool mixed = false;
  };
  std::uint64_t build = 0u;
  std::array<DrawnBuild, 2> drawn = {};
  std::array<RopeBuild, 2> kept = {};
};

// The rope draw the previous rope vertices were uploaded for: the player render, proxy and build.
struct RopeVerticesSource {
  std::uint64_t frame = UINT64_MAX;
  std::uintptr_t proxy = 0u;
  std::uint64_t build = 0u;
  bool operator==(const RopeVerticesSource&) const = default;
};

// A proxy's stage values the engine's evaluation gave at last player render's times in a player render.
struct LastTimesValues {
  std::uint64_t frame = UINT64_MAX;
  std::shared_ptr<const MaterialValues> values;
};

// How a SetMesh parameter without a value of last render got one: this render's value while the engine's inputs of it
// are unchanged, the interactive foliage values kept before their update, the bounds kept before the transform update,
// or the LOD fade computed from last render's view origin; otherwise why it got none.
enum class SetMeshFallback : std::uint8_t {
  WIND_INPUTS_UNCHANGED,
  CONSTANT_FOLIAGE,
  FOLIAGE_NOT_UPDATED,
  FOLIAGE_BEFORE_UPDATE,
  BOUNDS_NOT_UPDATED,
  BOUNDS_BEFORE_UPDATE,
  ORIENTATION_NOT_UPDATED,
  CONSTANT_LOD_FADE,
  LOD_FADE_BY_DISTANCE,
  TRANSFORM_UPDATES_NOT_RECORDED,
  NOT_STATIC_MESH_ELEMENT,
  RENDERING_NOT_THREADED,
  HISTORY_LOST,
  NO_VALUE_THIS_RENDER,
  ADDED_SINCE_LAST_RENDER,
  TRANSFORM_UPDATED,
  WIND_SOURCES_NOT_KEPT,
  WIND_SOURCES_CHANGED,
  OTHER_FOLIAGE_FUNCTION,
  LOD_FADE_ORIGIN_NOT_KEPT,
  COUNT,
};
constexpr std::array<const char*, static_cast<std::size_t>(SetMeshFallback::COUNT)> SET_MESH_FALLBACK_NAMES = {
    "wind inputs unchanged", "constant foliage", "foliage not updated", "foliage kept before its update", "position and radius not updated",
    "position and radius kept before the transform update", "orientation not updated", "constant LOD fade",
    "LOD fade by view distance from last render's view origin",
    "transform updates since last render not recorded (last render not resolving)", "orientation of an element other than the scene info's static mesh",
    "rendering not threaded since last render", "history lost",
    "no value this render", "scene info added since last render", "transform updated since last render", "wind sources of last render not kept",
    "wind sources changed", "another foliage function", "LOD fade by view distance without last render's view origin"};

// The slot 10 constants a depth priority group's base pass fill left in the engine's global in a player render.
struct GroupConstants {
  std::uint64_t frame = UINT64_MAX;
  std::vector<float> values;
  // The render's fills of the group for other views left other values.
  bool ambiguous = false;
};

// A primitive section's engine-set constants as the engine's RHI held them at its first player-view draw of a frame, by
// frame parity, by stage * 16 + slot (up to the rows the shader declares).
struct RecordedConstants {
  std::array<std::unordered_map<std::uint32_t, std::vector<float>>, 2> rows;
  std::array<std::uint64_t, 2> frames = {UINT64_MAX, UINT64_MAX};
  // A primitive section's: the record identifier of the index buffer it drew through (0: none), whose address another
  // buffer may take.
  std::array<std::uint64_t, 2> index_lifetimes = {};
  // The engine objects its key names: the scene info and the index buffer.
  std::array<KeyedObjectPart, 2> listed_under = {};
};

// A primitive's LocalToWorld before the engine's transform update or re-attach of it this frame, which it showed until
// then; none for a re-attach whose component was removed before the last player render.
struct ProxyTransform {
  std::optional<std::array<float, 16>> before;
  std::uint64_t frame = UINT64_MAX;
  // A re-attach added the scene info since the last player render.
  bool added = false;
  // A transform update's: the scene info's bounds before it, which last frame's material SetMesh read: the origin and
  // sphere radius (ObjectWorldPositionAndRadius), and the box extent.
  struct BoundsBefore {
    std::array<float, 4> position_and_radius = {};
    std::array<float, 3> extent = {};
  };
  std::optional<BoundsBefore> bounds_before;
};

// A mesh particle's LocalToWorld as the engine's vertex factory uploaded it (translated by the view's PreViewTranslation)
// at its last draw in a frame.
struct DrawnTransform {
  std::uint64_t frame = UINT64_MAX;
  // The serial of the slot's last PreSpawn when drawn: the particle the slot held.
  std::uint64_t spawn = 0u;
  std::array<float, 16> uploaded = {};
};
struct PoolUpdate {
  std::uint64_t serial = 0u;
  std::vector<std::byte> records;
  std::vector<std::uint32_t> ids;
  std::vector<std::uint64_t> adds;
};

// For a pool or CPU-instanced mesh emitter drawn last frame, this frame's instances as last frame showed them: per
// instance, last frame's record of the same particle (this frame's own record where it has none), whether it has none,
// and last frame's ZOffset ([data+0x188] for pools, 0 for RenderInstanced 0xA5D2C0), which the engine added to the
// view's PreViewTranslation z around the draw.
struct PoolLastFrame {
  std::vector<std::byte> records;
  std::vector<bool> unpaired;
  float z_offset = 0.f;
};

// A CPU-instanced mesh emitter's (RenderInstanced 0xA5D2C0) snapshot captured at RHIUnlockVertexBuffer: the 64-byte
// instance records written to the dynamic instance buffer and per-instance (slot, PreSpawn serial) keys (both owned by
// unique_ptr so construction and transfer never invoke noexcept Debug vector proxy allocations).
struct CpuInstancedSnapshot {
  std::unique_ptr<std::byte[]> records;
  std::size_t record_bytes = 0u;
  std::unique_ptr<std::pair<std::uint16_t, std::uint64_t>[]> keys;
  std::size_t count = 0u;
};

// Why a moving draw without its own last frame found none from the engine's data either (Debug log).
enum class PreviousMiss : std::uint8_t {
  NO_SETUP,
  NO_CHUNK,
  NO_BONES,
  NO_VIEW_TRANSLATION,
  NO_UPLOAD,
  NOT_KEPT,
  NO_VIEW_COPIES,
  REWRITTEN_STREAM,
  MORPHING,
  SINGULAR_TRANSFORM,
  NO_MATERIAL_COPY,
  NO_OBJECT_TRANSFORM,
  NO_LAST_TRANSFORM,
  NO_PAIRED_INSTANCE_RECORDS,
  NO_INSTANCE_STREAM,
  NO_TRANSLATION_PARAMETER,
  APEX_CHUNKS,
  NO_GROUP_CONSTANTS,
  COUNT,
};
constexpr std::array<const char*, static_cast<std::size_t>(PreviousMiss::COUNT)> PREVIOUS_MISS_NAMES = {
    "without the engine's setup for their mesh element",
    "whose vertex factory is in no skeletal mesh object's current level of detail",
    "without last frame's palette",
    "without last frame's PreViewTranslation",
    "whose upload failed",
    "keeping nothing",
    "without view copies of both frames",
    "over vertex streams the CPU wrote this frame",
    "with morph target deltas",
    "with a singular transform",
    "without last frame's material constants",
    "without last frame's object constants",
    "without last frame's LocalToWorld",
    "of an instanced emitter without last frame's records paired (not drawn last frame, or its update, snapshot or pairing not kept)",
    "without a bound stream of the engine's instance buffer, or with a draw count other than the engine's",
    "whose vertex shader has no instanced translation parameter from the engine's Set, was handed two, or has it in a slot the replay binds over",
    "of an APEX scene proxy, whose chunks' last frame the engine keeps nowhere",
    "without last render's slot 10 fill of the depth priority group whose fill is bound",
};

// A version of an engine-written buffer as a player render drew it, with its bytes when they were kept and the morph
// rebuild's inputs when it wrote it; mixed when that render drew two versions of it. The binding (offset, stride) of its
// first draw, and whether a draw bound it at another.
struct DrawnVersion {
  std::uint64_t frame = UINT64_MAX;
  std::uint64_t version = 0u;
  std::shared_ptr<const std::vector<std::byte>> bytes;
  bool mixed = false;
  std::shared_ptr<const MorphInputs> morph_inputs;
  std::pair<std::uint32_t, std::uint32_t> binding = {};
  bool several_bindings = false;
};

// A player render's binds of an engine-written buffer through input layouts not known: the version the first bound, and
// whether another bound another version.
struct UnknownLayoutBinds {
  std::uint64_t frame = UINT64_MAX;
  std::uint64_t version = 0u;
  bool mixed = false;
};

// A vertex or index buffer the engine's RHI locked for writing or a draw read: an identifier no other record had (a buffer
// at a destroyed one's address gets another), the version its unlocks raised, the player render of
// its last unlock, the return address of the lock that wrote the current version, whether it is mapped (DYNAMIC), the
// open lock's block, range and return address, the current version's whole bytes when kept, the morph targets and
// weights its rebuild read when the engine's morph delta rebuild wrote it, and the version each of the last two player
// renders drew.
struct EngineWrittenBuffer {
  std::uint64_t lifetime = 0u;
  std::uint64_t version = 0u;
  std::uint64_t written_render = UINT64_MAX;
  std::uintptr_t writer = 0u;
  bool dynamic = false;
  const std::byte* locked = nullptr;
  std::uint32_t locked_offset = 0u;
  std::uint32_t locked_size = 0u;
  std::uintptr_t locked_writer = 0u;
  std::uint32_t byte_width = 0u;
  std::shared_ptr<const std::vector<std::byte>> bytes;
  std::shared_ptr<const MorphInputs> morph_inputs;
  std::array<DrawnVersion, 2> drawn = {};
  // The binds of each of the last two player renders through input layouts not known, at a binding that may be read.
  std::array<UnknownLayoutBinds, 2> unknown_layout_binds = {};
};

// An add-on copy of an engine-written vertex buffer's bytes at one version, bound in its place by replays.
struct ReplayedStream {
  ID3D11Buffer* copy = nullptr;
  std::uint64_t version = 0u;
};

// A constant buffer's values as the CPU last uploaded it whole, and the frame of that upload.
struct UploadedConstants {
  std::vector<float> values;
  std::uint64_t frame = UINT64_MAX;
};

// Why a draw got no motion, mask or replay, or a frame no resolve: the game's draw or scene stays.
// The engine calls whose draws come after the scene fog: RenderDPGEnd's calls after its lighting-only runner call for depth priority
// group 1, and the group begin and RenderDPGEnd calls of groups 2-5.
enum class AfterFogBracket : std::uint8_t {
  DISTORTION,
  TRANSLUCENCY,
  RADIAL_BLUR,
  LIGHT_SHAFTS,
  VELOCITIES,
  WORLD_MATERIAL_EFFECTS,
  GROUP_BEGIN,
  RENDER_DPG_END,
};
constexpr std::array<const char*, 8> AFTER_FOG_BRACKET_NAMES = {"Distortion", "Translucency", "radial blur", "LightShafts", "Velocities",
                                                                "World MaterialEffects runner", "group begin (groups 2-5)", "RenderDPGEnd (groups 2-5)"};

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
  PARTICLE_OUTSIDE_EFFECTS,
  PARTICLE_NOT_QUALIFYING,
  PARTICLE_RING_BUFFER,
  PARTICLE_NO_ENGINE_CONSTANTS,
  PARTICLE_WRITTEN_BEFORE_REPLAY,
  PARTICLE_EFFECT_COLOR_SIZE,
  NO_UPSCALER_FRAME,
  NO_PLAYER_VIEW,
  HOST_STARTING,
  MESH_WITHOUT_SETUP,
  OUTSIDE_MESH_DRAW,
  OTHER_PASS,
  HISTORY_INDICES_CHANGED,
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
    {.text = "motion: drawn after the fog or the upscaler or outside the player render, without a resolve at the previous player render, or with anti-aliasing off", .shader_stage = nullptr, .logs_first = false},
    {.text = "motion: not a moving mesh's vertex shader", .shader_stage = nullptr, .logs_first = false},
    {.text = "motion: a static mesh's shader reads no cb7 transform and does not animate", .shader_stage = "vertex shader", .logs_first = true},
    {.text = "motion: no depth target", .shader_stage = "vertex shader", .logs_first = true},
    {.text = "motion: not the main depth", .shader_stage = "vertex shader", .logs_first = true},
    {.text = "motion: no cb7 transform uploaded this frame", .shader_stage = "vertex shader", .logs_first = true},
    {.text = "motion: a rigid mesh without the engine's transform update or re-attach since the last player render", .shader_stage = "vertex shader", .logs_first = true},
    {.text = "motion: writes no depth (a decal)", .shader_stage = "vertex shader", .logs_first = true},
    {.text = "motion: a CPU-built mesh writes neither color nor depth", .shader_stage = "vertex shader", .logs_first = true},
    {.text = "motion: the vertex shader cannot stream out", .shader_stage = "vertex shader", .logs_first = true},
    {.text = "motion history: no positions from last frame", .shader_stage = "vertex shader", .logs_first = true},
    {.text = "motion history: the vertex count differs from last frame's", .shader_stage = "vertex shader", .logs_first = true},
    {.text = "motion history: no view buffer copy for both frames", .shader_stage = "vertex shader", .logs_first = true},
    {.text = "particle replay: drawn after this frame's resolve or outside the player render", .shader_stage = nullptr, .logs_first = false},
    {.text = "particle replay: last frame did not resolve, or the replay is off", .shader_stage = nullptr, .logs_first = false},
    {.text = "particle replay: not a scene translucency draw, the rain function, a held-back material, the particle upsample composite or, in a later group, a time-driven material", .shader_stage = nullptr, .logs_first = false},
    {.text = "particle replay: not drawn into the engine's scene color surface", .shader_stage = "pixel shader", .logs_first = true},
    {.text = "particle replay: a held-back draw binds an RHI ring buffer without the CPU's vertices; drawn in place", .shader_stage = "pixel shader", .logs_first = true},
    {.text = "particle replay: a held-back draw binds a constant buffer without the engine RHI's CPU copy; drawn in place", .shader_stage = "pixel shader", .logs_first = true},
    {.text = "particle replay: an engine lock wrote a buffer a held-back draw binds before its replay; not replayed", .shader_stage = "pixel shader", .logs_first = true},
    {.text = "particle replay: the scene color surface changed size since the upscaler made the effect color; no effect color until the upscaler remakes it", .shader_stage = nullptr, .logs_first = false},
    {.text = "resolve: the upscaler returned no frame", .shader_stage = nullptr, .logs_first = true},
    {.text = "resolve: no player view recorded at InitViews in this player render", .shader_stage = nullptr, .logs_first = true},
    {.text = "resolve: the host is still starting", .shader_stage = nullptr, .logs_first = true},
    {.text = "motion: a mesh element draw without its engine setup", .shader_stage = "vertex shader", .logs_first = true},
    {.text = "motion: outside the engine's mesh draw", .shader_stage = "vertex shader", .logs_first = true},
    {.text = "motion: a mesh draw in a pass other than base, translucency or depth only", .shader_stage = nullptr, .logs_first = false},
    {.text = "motion history: the index buffer was written or replaced since last frame's positions", .shader_stage = "vertex shader", .logs_first = true},
}};

// The material values the draws of one material proxy, stage and pass read in each player render, by frame parity, kept
// per scene info and per proxy: the values of the stage's last Set of the proxy before the render's last such draw,
// null where that Set evaluated into a temporary instead of the proxy's cache; ambiguous where the render's draws read
// different values.
struct DrawnMaterialValues {
  std::uintptr_t proxy = 0u;
  std::size_t stage = 0u;
  std::optional<MeshPass> pass;
  std::array<std::uint64_t, 2> frames = {UINT64_MAX, UINT64_MAX};
  std::array<std::shared_ptr<const MaterialValues>, 2> values;
  std::array<bool, 2> ambiguous = {};
  // A long-lived proxy (one whose last render the proxy record keeps) at the entry's first draw: its entry ends only at the
  // proxy's release.
  bool kept_proxy = false;
};

// Last render's material values of each long-lived material render proxy (a MaterialInstanceConstant or
// MaterialInstanceTimeVarying resource, or a UMaterial default instance), read by draws of any scene info, by proxy, and
// the player render of each MaterialInstance resource's last parameter or parent command. Written and read on the render
// thread; the proxy's release, on the game thread for these kinds, erases both. Also the player render of the last entry
// or return of a writer of what a proxy resolves to that stamped each FMaterial, shader map or MaterialInstance, by
// address, written on the writers' threads.
struct ProxyMaterialRecords {
  std::shared_mutex mutex;
  std::unordered_map<std::uintptr_t, std::vector<DrawnMaterialValues>> records;
  std::unordered_map<std::uintptr_t, std::uint64_t> written_renders;
  std::unordered_map<std::uintptr_t, std::uint64_t> resolution_stamps;
};

// Why a draw found none of last render's material values for a stage: the stage's Set this render evaluated into a
// temporary; render history lost; no player-view draw of the scene info recorded; the scene info's draws recorded,
// none with the proxy; none with the proxy in the pass; the entry's last draw before last render; last render's draws
// read different values; last render's draws ran the stage without a Set of the proxy before them (another proxy's, or
// a temporary);
// a proxy whose resolved shader map changed since last render; and, where the scene info's record gave none: a proxy
// of a kind without a kept record, no draw of any scene info with the proxy in the stage and pass last render,
// or such draws that read different values or a temporary's.
enum class LastDrawnMiss : std::uint8_t {
  TEMPORARY_THIS_RENDER,
  HISTORY_LOST,
  SCENE_INFO_NOT_RECORDED,
  PROXY_NOT_RECORDED,
  PASS_NOT_RECORDED,
  NOT_DRAWN_LAST_RENDER,
  AMBIGUOUS,
  NO_SET_IN_RUN_STAGE,
  SHADER_MAP_CHANGED,
  PROXY_KIND_NOT_KEPT,
  PROXY_NOT_DRAWN_LAST_RENDER,
  PROXY_AMBIGUOUS,
  COUNT,
};
constexpr std::array<const char*, static_cast<std::size_t>(LastDrawnMiss::COUNT)> LAST_DRAWN_MISS_NAMES = {
    "Set into a temporary this render", "render history lost", "scene info not recorded", "proxy not recorded for the scene info",
    "pass not recorded for the proxy", "not drawn last render", "ambiguous last render",
    "stage run last render without the proxy's Set", "material's shader map changed since last render", "proxy of a kind without a kept record",
    "proxy not drawn in the stage and pass last render",
    "proxy's draws last render ambiguous or of a temporary"};

// Whether every input of a proxy's stage values held between last player render and this one, or the first that may not
// have: every input held; every input but the render context's times held (the stage reads Time or RealTime, or the
// chain holds a MaterialInstanceTimeVarying over-time curve); the stage's time reads not taken this render, an expression
// reading a flipbook, rendering not threaded through both renders, a writer of what the proxy resolves to running or
// stamping an object GetMaterial reads this render or last, the engine's selection colors on or its unselected color
// changed (a default instance's color parameter), a parameter or parent command on a MaterialInstance resource of the
// chain, or a proxy of another kind in the chain. Where only the times changed, the values evaluated at last render's
// times, or why none: the Set's context not at this render's times, last render's times not recorded.
enum class UnchangedMaterial : std::uint8_t {
  UNCHANGED,
  TIME_ONLY,
  TIME_READS_UNREAD,
  READS_FLIP_BOOK,
  RENDERING_NOT_THREADED,
  RESOLUTION_WRITTEN,
  SELECTION_COLORS,
  INSTANCE_WRITTEN,
  OTHER_PROXY_KIND,
  EVALUATED_AT_LAST_TIMES,
  SET_NOT_AT_RENDER_TIMES,
  LAST_TIMES_NOT_RECORDED,
  COUNT,
};
constexpr std::array<const char*, static_cast<std::size_t>(UnchangedMaterial::COUNT)> UNCHANGED_MATERIAL_NAMES = {
    "this render's values taken", "only the times changed", "time reads not taken this render", "reads a flipbook", "rendering not threaded through both renders",
    "material resolution writer running or run this or last render", "selection colors on or unselected color changed", "MaterialInstance written",
    "other proxy kind in the chain", "evaluated at last render's times", "Set's times not this render's", "last render's times not recorded"};

// Why ShaderAnimatedDraw gave its answer, the stage it decided at (3: none), the stages whose expressions read Time or
// RealTime (bits 0-2) and the stages whose SetMesh this render binds a wind or foliage parameter (bits 0-2).
enum class AnimatedReason : std::uint8_t {
  NO_MESH_POSITION_CHANGE,
  READS_TIME,
  EXPRESSIONS_UNREAD,
  NO_SET_THIS_RENDER,
  NO_LAST_VALUES,
  VALUES_CHANGED,
  NO_SET_MESH_THIS_RENDER,
  SET_MESH_CHANGED,
  HOLDS_STILL,
  COUNT,
};
constexpr std::array<const char*, static_cast<std::size_t>(AnimatedReason::COUNT)> ANIMATED_REASON_NAMES = {
    "still: no mesh position change", "animated: reads time or a flipbook", "animated: expressions unread", "animated: no Set of the proxy this render",
    "animated: no last render values", "animated: values changed", "animated: no SetMesh this render", "animated: a SetMesh parameter changed or missing",
    "still: holds still"};

#ifndef NDEBUG
// Why a player render's draw of a scene info recorded no material values (bits): no material proxy, a pass without
// history, outside the player's view family, no material SetMesh of the draw's mesh element, anti-aliasing not resolving.
enum UnrecordedDrawReason : std::uint8_t {
  UNRECORDED_NO_MATERIAL = 0x1u,
  UNRECORDED_OTHER_PASS = 0x2u,
  UNRECORDED_NOT_PLAYER_VIEW = 0x4u,
  UNRECORDED_NO_SET_MESH = 0x8u,
  UNRECORDED_NOT_RESOLVING = 0x10u,
};
// The engine's occlusion test of a primitive in a player render's InitViews: not tested, occluded, not occluded and
// counted unoccluded (its LastRenderTime written), or not occluded without that.
enum class OcclusionResult : std::uint8_t {
  NOT_TESTED,
  OCCLUDED,
  UNOCCLUDED,
  NOT_OCCLUDED_UNCOUNTED,
};
// A scene info's player renders, by frame parity: the render, the engine's occlusion test of it, and the passes (bit
// per MeshPass, bit 15 without a pass) of its draws that recorded their material values and of those that did not,
// with their reasons.
struct SceneInfoDraws {
  std::array<std::uint64_t, 2> frames = {UINT64_MAX, UINT64_MAX};
  std::array<OcclusionResult, 2> occlusion = {};
  std::array<std::uint16_t, 2> recorded_passes = {};
  std::array<std::uint16_t, 2> unrecorded_passes = {};
  std::array<std::uint8_t, 2> unrecorded_reasons = {};
};
// A draw without last render's material values of its scene info: why (the scene info's LastDrawnMiss and the proxy's
// after it, or COUNT for a SetMesh parameter without last render's value), renders since the entry's draw in last render's parity (0: none kept),
// whether a draw of it was seen last render (0 no, 1 recorded in another pass, 2 recorded in this pass, 3 only
// unrecorded), the engine's occlusion test of it last render, whether the engine's LastVisibilityChangeTime is this
// render's world time (relevant after a gap), the unrecorded draws' reasons and passes, and this render's pass.
struct NotDrawnLastRenderNote {
  LastDrawnMiss miss = LastDrawnMiss::COUNT;
  LastDrawnMiss proxy_miss = LastDrawnMiss::COUNT;
  // For a SetMesh parameter: the scene info proxy's vtable and its GetFoliageParameters (vtable +0x40), the scene's wind
  // source count, and whether an interactive foliage update of the proxy ran since last render.
  std::uintptr_t foliage_proxy_vtable = 0u;
  std::uintptr_t foliage_function = 0u;
  std::int32_t wind_sources = 0;
  bool foliage_updated = false;
  std::uint8_t renders_since_recorded = 0u;
  std::uint8_t last_render = 0u;
  OcclusionResult last_occlusion = OcclusionResult::NOT_TESTED;
  bool relevant_after_gap = false;
  std::uint8_t unrecorded_reasons = 0u;
  std::uint16_t unrecorded_passes = 0u;
  std::uint16_t pass = 0u;
  auto operator<=>(const NotDrawnLastRenderNote&) const = default;
};
#endif

constexpr std::array<std::string_view, static_cast<std::size_t>(MeshPass::COUNT)> MESH_PASS_NAMES = {
    "base", "base with fog density", "depth only", "velocity", "shadow depth", "modulated shadow", "dynamic light", "distortion", "fog", "editor"};

// BatmanAC.exe's SetMeshRenderState(view, scene info, mesh element, back-face index, entry), of every drawing policy and
// of FMeshDrawingPolicy. __thiscall with five stack arguments: ret 14h.
using MeshRenderStateFunction = std::uintptr_t(__thiscall*)(void*, void*, void*, void*, std::uint32_t, void*);

// The parts of a moving draw's key, in the order the key mixes them.
using DrawKeyParts = std::array<std::uint64_t, 19>;

[[nodiscard]] constexpr std::uint64_t BuildDrawKey(const DrawKeyParts& parts) {
  std::uint64_t key = FNV1A_OFFSET_BASIS;
  for (std::uint64_t value : parts) {
    key = Fnv1a(key, value);
  }
  return key;
}
#ifndef NDEBUG
constexpr std::array<const char*, std::tuple_size_v<DrawKeyParts>> DRAW_KEY_PART_NAMES = {
    "vertex shader", "indexed", "index buffer", "index offset", "count", "first index", "base vertex", "scene info", "skinned mesh object",
    "hull shader", "domain shader", "mesh particle", "instanced owner", "element +0x80", "element +0xA0",
    "element +0xA4", "pass", "back-face index", "element +0x84"};
#endif

// Which scene render a FSceneRenderer::Render call is: the player's view family, the extra family the viewport client
// draws before it, or one the engine builds elsewhere (scene captures).
enum class SceneRender : std::uint8_t {
  NONE,
  PLAYER,
  EXTRA_FAMILY,
  CAPTURE,
};

// Render-thread state of the upscaling pass.
#ifndef NDEBUG
// Rebuild check (Debug): the values of the constant buffers a captured draw's last frame is rebuilt for, by stage * 16
// + slot, and the frame they are from.
struct DrawConstants {
  std::uint64_t frame = UINT64_MAX;
  std::unordered_map<std::uint32_t, std::vector<float>> values;
};
// Rebuild check (Debug), per stage and slot: draws compared, draws whose rebuilt values differ from their own last
// frame's, which rows differed, and draws without the CPU's values of either.
struct RebuildCheck {
  std::uint32_t compared = 0u;
  std::uint32_t differing = 0u;
  std::bitset<128> rows;
  std::uint32_t unshadowed = 0u;
};
// Transform note (Debug): per scene info and frame parity, the engine's transform updates of the primitive that frame,
// those after its moved static draw that frame, and its proxy's LocalToWorld at that draw.
struct TransformTrace {
  std::uint64_t frame = UINT64_MAX;
  std::uint32_t updates = 0u;
  std::uint32_t updates_after_draw = 0u;
  std::uint64_t drawn_frame = UINT64_MAX;
  std::array<float, 16> drawn = {};
  // The mesh elements its draws in the player's family view passed SetMesh that frame, and their distinct uploaded
  // LocalToWorlds.
  std::vector<std::uintptr_t> elements;
  std::vector<std::array<float, 16>> local_to_worlds;
};
// Moved static draws with their own last frame whose rebuilt LocalToWorld is compared with their own, and of those that
// differ, non-exclusive, what the traces show and how this frame's three sources of the bound b7 rows 0-3 agree: the
// game's upload as the add-on recorded it, the RHI's CPU copy and the vertex factory's SetMesh.
constexpr std::array<const char*, 22> TRANSFORM_NOTE_NAMES = {
    "compared", "differ", "updated this frame before the draw", "updated last frame", "updated last frame after its draw",
    "updated twice or more last frame", "updated in neither frame", "whose upload this frame is not the proxy's LocalToWorld",
    "matching the proxy's LocalToWorld as drawn last frame", "set up by SetMesh", "with the RHI's copy of b7",
    "whose upload equals the RHI's copy", "whose upload equals SetMesh's", "whose RHI copy equals SetMesh's",
    "with an element on the stack", "with an FStaticMesh element",
    "with another heap element", "whose primitive drew several elements last frame", "whose primitive drew several LocalToWorlds last frame",
    "whose own last frame is one of its primitive's LocalToWorlds last frame", "whose element was drawn last frame",
    "whose draw key came before in the frame"};
// Shadow replay (Debug): draws with their own last frame replay it from engine data too, one per source and frame in
// turn, so that a wrong source shows without a draw that needs it.
constexpr std::array<const char*, 4> SHADOW_SOURCE_NAMES = {"skinned (bones and fold)", "CPU streams (kept copies)", "shader-animated (material history)",
                                                            "moved static (transform hook)"};
// A sampled draw's own last-frame positions and the shadow's, back to back in staging (bytes each), and what drew them.
struct ShadowSample {
  ID3D11Buffer* staging = nullptr;
  UINT bytes = 0u;
  std::uint64_t frame = UINT64_MAX;
  std::uint32_t vertex_shader = 0u;
  std::uintptr_t scene_info = 0u;
};
// Per source and log window: draws sampled, those whose replay missed (by reason), those compared, those whose every
// vertex lies within 0.05 px of its own, and the largest distance in pixels with its draw and vertex.
struct ShadowTally {
  std::uint32_t sampled = 0u;
  std::array<std::uint32_t, static_cast<std::size_t>(PreviousMiss::COUNT)> misses = {};
  std::uint32_t compared = 0u;
  std::uint32_t within = 0u;
  float largest = 0.f;
  std::uint32_t largest_vertex_shader = 0u;
  std::uintptr_t largest_scene_info = 0u;
  std::uint32_t largest_vertex = 0u;
};
#endif

// The instanced translation parameter of a particle instanced mesh vertex shader, as the engine's Set hands it to the
// RHI: VS constant slot, byte offset and size (at most 12 bytes; the engine writes none at 0). Conflicting once a Set
// handed the same D3D shader another.
struct InstancedTranslationParameter {
  std::uint16_t slot = 0u;
  std::uint16_t offset = 0u;
  std::uint16_t size = 0u;
  bool conflicting = false;
};

// A rigid or shader-animated mesh taking the stream-out path: with this frame's object constants (VS b7), or
// shader-animated without them (drawn in order).
enum class MeshRoute : std::uint8_t {
  NONE,
  WITH_OBJECT_ROWS,
  ANIMATED_IN_ORDER,
};

// What MarkCharacter classified a moving draw as, from the engine's setup of its mesh element and the bound pipeline, and
// what the pieces that pair it with last frame found for it.
struct MarkedDraw {
  std::uint32_t vertex_shader = 0u;
  std::uint32_t hull_shader_hash = 0u;
  std::uint32_t domain_shader_hash = 0u;
  bool tessellated = false;
  bool skinned = false;
  // A sprite, beam, trail or lens flare vertex factory's draw.
  bool particle_sprites = false;
  bool mesh_particle = false;
  // A mesh particle with its emitter's spawn serials: its emitter's slot, and the particle the slot holds.
  bool particle_setup = false;
  std::uint64_t particle_slot = 0u;
  std::uint64_t particle_element = 0u;
  // A draw of the sprite fill's quads with its emitter data's record: the emitter instance and each slot's spawn serial.
  std::uintptr_t sprite_instance = 0u;
  std::shared_ptr<const std::vector<std::uint64_t>> sprite_spawns;
  bool sprite_quads = false;
  bool instanced_emitter = false;
  bool reads_object_transform = false;
  std::uint16_t vertex_constant_slots = 0u;
  // The rows each stage's shader declares per slot, for the Debug rebuild check.
  std::array<std::array<std::uint16_t, VERTEX_CONSTANT_SLOTS>, 3> declared_rows = {};
  ID3D11GeometryShader* stream_out_shader = nullptr;
  std::uint32_t position_register = UINT32_MAX;
  std::uint32_t domain_position_register = UINT32_MAX;
  bool shader_animated = false;
  MeshRoute mesh_route = MeshRoute::NONE;
  // False for a CPU-built pass without depth writes, which keeps its place in the draw order but marks nothing.
  bool draws_depth = true;
  bool cpu_built = false;
  const ProxyTransform* moved_transform = nullptr;
  bool added_since_last_render = false;
  bool shown_nowhere_last_frame = false;
  bool apex_chunks = false;
  bool player_view_rope_draw = false;
  // Its draw call draws the build the proxy drew in the player's view last render, and only that one: the engine copied
  // that build's vertices and indices unchanged into this draw's buffers, which hold last frame's shape.
  bool cached_rope_build = false;
  // Or it draws a build the proxy did not draw last render: when last render drew only the build before it, whose points
  // hold every key of this build, this build's vertices at last frame's positions; else the miss that keeps its mask.
  bool rope_rebuild_draw = false;
  const std::vector<std::byte>* rebuilt_rope_vertices = nullptr;
  std::optional<RopeRebuildMiss> rope_rebuild_miss;
#ifndef NDEBUG
  RopeClass rope_rebuild_class = RopeClass::NONE;
#endif
  bool replays_rope_build = false;
  const VelocityPipeline* velocity_pipeline = nullptr;
  bool draws_velocity = false;
  bool physx_pool = false;
  bool cpu_instanced = false;
  bool pool_instanced = false;
  bool captures = false;
  // The engine's setup of the captured draw's mesh element: its material parameters and its mesh LocalToWorld.
  bool material_setup = false;
  bool mesh_transform_setup = false;
  std::uintptr_t scene_info = 0u;
  std::uintptr_t material = 0u;
  // A pool's or CPU-instanced emitter's instanced draw: the slot of the engine's instance buffer, whether the engine draws
  // one instance per record there, the shader's instanced translation parameter, and a CPU-instanced emitter's last frame.
  std::optional<UINT> pool_instance_slot;
  bool pool_instance_stream = false;
  std::optional<InstancedTranslationParameter> pool_translation;
  std::shared_ptr<const PoolLastFrame> cpu_last_frame;
  // A sprite draw's quads as last render drew their particles, the quads it did not, and last render's VS b0.
  std::vector<std::byte> sprite_previous_vertices;
  std::vector<bool> sprite_unpaired;
  const std::vector<float>* sprite_previous_constants = nullptr;
  // Zeros for the streamed positions of the longest run of instances or quads without last frame's record.
  std::vector<std::byte> unpaired_zeros;
};

}  // namespace batmanac::upscaling
