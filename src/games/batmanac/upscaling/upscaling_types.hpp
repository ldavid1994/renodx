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

// FNV-1a over 64-bit values. Every add-on key for draws, pipelines and layouts starts from this basis.
constexpr std::uint64_t FNV1A_OFFSET_BASIS = 14695981039346656037ull;

[[nodiscard]] constexpr std::uint64_t Fnv1a(std::uint64_t hash, std::uint64_t value) {
  return (hash ^ value) * 1099511628211ull;
}

constexpr std::array<float, 4> CLEAR_COLOR = {0.f, 0.f, 0.f, 0.f};
// Clear the motion targets to unknown motion, which marks pixels where no draw wrote a vector.
constexpr std::array<float, 4> MOTION_CLEAR_COLOR = {CHARACTER_MOTION_UNKNOWN, CHARACTER_MOTION_UNKNOWN, 0.f, 0.f};

// BatmanAC.exe's InitViews, __thiscall on the renderer with no stack arguments.
using InitViewsFunction = void(__thiscall*)(void*);

// UE3 FMatrix: row-major, row vectors (clip = position * matrix).
struct Matrix4 {
  std::array<float, 16> m = {};
};

struct ViewMatrices {
  Matrix4 view_matrix = {};
  // The projection without the jitter added by the add-on.
  Matrix4 projection_matrix = {};
  // Image shift caused by the jitter, in pixels (x right, y down).
  std::array<float, 2> jitter_pixels = {};
};

// The jitter that the add-on wrote into a view's projection, in pixels at CalcSceneView's size and as the NDC offsets
// added to the projection's [2][0] and [2][1].
// Stored with the camera's ViewTarget.Target at that CalcSceneView (0 for none).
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
  // Whether a jitter sample was applied to the view's projection.
  bool jittered = false;
  // FViewInfo +0x240, the negated view origin.
  std::array<float, 3> pre_view_translation = {};
  // The camera's ViewTarget.Target at the view's CalcSceneView. 0 for none, or without a jitter record.
  std::uintptr_t view_target = 0u;
  // FViewInfo +0x1608 bit 0x10 after InitViews: the engine discards last frame's results for this view. When the view
  // state's previous record has a ViewTarget, InitViews' instant-switch term is excluded.
  bool engine_history_reset = false;
};

struct ComputeTarget {
  reshade::api::resource resource = {0};
  reshade::api::resource_view srv = {0};
  // View passes write through either the UAV or the RTV, so only one of them is set.
  reshade::api::resource_view uav = {0};
  reshade::api::resource_view rtv = {0};
};

// Destroys the target's views and texture and resets it.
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

// Arguments of a game draw, used to issue the same draw again. The copy either replaces the game's draw or renders with
// other targets and shaders.
struct DrawArguments {
  bool indexed = false;
  // Index count for an indexed draw, otherwise vertex count.
  UINT count = 0u;
  UINT instance_count = 0u;
  // First index for an indexed draw, otherwise first vertex.
  UINT first = 0u;
  // Zero for a non-indexed draw.
  INT base_vertex = 0;
  UINT first_instance = 0u;
};

constexpr UINT VERTEX_CONSTANT_SLOTS = D3D11_COMMONSHADER_CONSTANT_BUFFER_API_SLOT_COUNT;
// Number of game vertex streams cached for a moving draw. A tessellated draw's velocity copies read last frame's
// streams at this offset past the game's input slots.
constexpr UINT CAPTURED_VERTEX_BUFFER_SLOTS = 16u;
constexpr UINT PREVIOUS_VERTEX_BUFFER_SLOT = CAPTURED_VERTEX_BUFFER_SLOTS;
// Semantic prefix of the previous-frame registers in a velocity copy's signatures and input layout. The game's semantic
// follows it.
constexpr std::string_view VELOCITY_SEMANTIC_PREFIX = "PREV_";

// Range of one constant buffer's values within a draw's cached constants. A count of 0 means none.
struct KeptConstantRange {
  std::uint32_t offset = 0u;
  std::uint32_t count = 0u;
};

// Engine objects that are part of a hashed record key. Destroying one erases the record.
// They are the scene info, GPU-skin mesh object, emitter instance (of a CPU-instanced mesh emitter or a sprite
// emitter), pool, vertex factory and index buffer (by its resource handle).
enum class KeyedObject : std::uint8_t {
  SCENE_INFO,
  MESH_OBJECT,
  EMITTER_INSTANCE,
  POOL,
  VERTEX_FACTORY,
  INDEX_BUFFER,
  COUNT,
};

// Record maps whose keys are hashes of their parts, in the order used by a keyed object's lists.
enum class HashedRecord : std::uint8_t {
  CAPTURED_CONSTANTS,
  PRIMITIVE_CONSTANTS,
  PARTICLE_TRANSFORMS,
  COUNT,
};

// One engine object in a record's key. An object of 0 means none.
struct KeyedObjectPart {
  KeyedObject kind = KeyedObject::COUNT;
  std::uint64_t object = 0u;
};

// Cached state of a moving draw, used to compute its motion.
// - Tessellated draws cache the engine's bytes of their vertex, hull and domain constant buffers (bones, object
//   transform, view) and their vertex buffer bindings for the last two frames. The velocity copies read them as last
//   frame's.
// - Other draws stream out their clip positions into alternating buffers, so last frame's positions stay in the other
//   buffer.
struct CapturedConstants {
  // The engine's bytes of each constant buffer read by the velocity copies, stored back to back. Ranges are indexed by
  // stage (vertex, hull, domain) * VERTEX_CONSTANT_SLOTS + slot, and are empty for non-tessellated draws.
  std::array<std::vector<float>, 2> constants = {};
  std::array<std::vector<KeptConstantRange>, 2> constant_ranges = {};
  std::array<bool, 2> constants_without_engine_bytes = {};
  // Whether a slot that the shaders read had no engine bytes.
  // The bound vertex buffers. The pointers are compared only and hold no reference. The lifetimes are their record
  // identifiers (0 for none).
  // Last frame's stream bytes are read with last frame's offsets and strides.
  std::array<std::array<std::uintptr_t, CAPTURED_VERTEX_BUFFER_SLOTS>, 2> vertex_streams = {};
  std::array<std::array<std::uint64_t, CAPTURED_VERTEX_BUFFER_SLOTS>, 2> vertex_stream_lifetimes = {};
  std::array<std::array<std::uint64_t, CAPTURED_VERTEX_BUFFER_SLOTS>, 2> vertex_stream_versions = {};
  std::array<std::array<UINT, CAPTURED_VERTEX_BUFFER_SLOTS>, 2> vertex_offsets = {};
  std::array<std::array<UINT, CAPTURED_VERTEX_BUFFER_SLOTS>, 2> vertex_strides = {};
  // The index buffer's record identifier (0 for none) and the input layout (compared only). The velocity copies read
  // last frame's streams with that layout's elements.
  std::array<std::uint64_t, 2> index_lifetimes = {};
  std::array<std::uintptr_t, 2> input_layouts = {};
  std::uint32_t latest = 0u;
  std::array<ID3D11Buffer*, 2> positions = {};
  // Index of the buffer that holds the newest positions.
  std::uint32_t latest_positions = 0u;
  // The last frame the draw was seen, the last frame its constants were cached, and the frame of its positions.
  std::uint64_t frame = UINT64_MAX;
  std::uint64_t copied_frame = UINT64_MAX;
  std::uint64_t positions_frame = UINT64_MAX;
  // Record identifier of the index buffer used to stream out the positions (0 for none).
  std::uint64_t positions_index_lifetime = 0u;
  // Engine objects in the draw's key: the scene info, mesh object, instanced owner, vertex factory and index buffer.
  std::array<KeyedObjectPart, 5> listed_under = {};
};

// Copies of a tessellated draw's vertex, hull and domain shaders that also evaluate last frame's shape. They are null
// when the shaders do not fit or a copy failed.
struct VelocityPipeline {
  static constexpr std::uint8_t NO_SLOT = 0xFFu;
  ID3D11VertexShader* vertex_shader = nullptr;
  ID3D11HullShader* hull_shader = nullptr;
  ID3D11DomainShader* domain_shader = nullptr;
  // The slot where each copy reads last frame's values of a constant buffer, or NO_SLOT for buffers that the game's
  // shader does not read.
  std::array<std::array<std::uint8_t, VERTEX_CONSTANT_SLOTS>, 3> previous_slots = {};
  // The vertex shader copy's bytecode, used to create its input layouts.
  std::vector<std::uint8_t> vertex_code;
};


// Streamed-out clip positions of a non-tessellated draw for this frame and last frame.
struct MotionObject {
  ID3D11Buffer* current = nullptr;
  // Null when the draw has no last-frame positions. The draw then writes only its mask and depth, without motion.
  ID3D11Buffer* previous = nullptr;
};

// Draws with motion or only a mask that share a depth target, viewport and rasterizer state.
struct MotionBatch {
  ID3D11DepthStencilView* depth_view = nullptr;
  D3D11_VIEWPORT viewport = {};
  // The game's rasterizer state for the batch with culling disabled, since the batch mixes meshes of every cull mode.
  // The motion triangles must match the depth those draws wrote, including depth bias.
  ID3D11RasterizerState* rasterizer_state = nullptr;
  D3D11_RASTERIZER_DESC rasterizer_desc = {};
  std::vector<MotionObject> objects;
};

// A skeletal mesh bone in the engine's layout: rotation quaternion, then translation with the scale in w.
struct BoneTransform {
  std::array<float, 4> rotation = {};
  std::array<float, 4> translation_scale = {};
};

// Morph targets and weights that a GPU-skin mesh object's last morph delta rebuild read, in the same order.
struct MorphInputs {
  std::vector<std::pair<std::uintptr_t, float>> targets;
};

// Inputs of the previous morph deltas: the player render, mesh object and LOD, and the morph inputs drawn last frame
// and this frame (null for no morphs).
struct MorphDeltasSource {
  std::uint64_t frame = UINT64_MAX;
  std::uintptr_t mesh_object = 0u;
  std::int32_t lod = -1;
  std::shared_ptr<const MorphInputs> drawn;
  std::shared_ptr<const MorphInputs> current;
  bool operator==(const MorphDeltasSource&) const = default;
};

// The pose a GPU-skinned mesh object had before the engine's first update of it this frame.
// - Bones are empty before its first update. The flags mark the bones written by its LOD's bone list. The others hold
//   stale values.
// - The morph fields record whether it drew with morph target deltas and the inputs of the rebuild that made them (null
//   when not seen).
struct ReplacedPose {
  std::vector<BoneTransform> bones;
  std::vector<bool> lod_bones;
  bool morphing = false;
  std::shared_ptr<const MorphInputs> morph_inputs;
  std::uint64_t morph_lifetime = 0u;
  std::uint64_t morph_version = 0u;
  std::uint64_t frame = UINT64_MAX;
};

// Contents of an engine bone palette array before its owner's first write this frame. The array holds 3x4 rows per bone
// at +0 and their count at +4.
// The explosive gel's GPU-skin vertex factories and UE3's APEX bone buffers rewrite their arrays in place.
struct ReplacedPalette {
  std::vector<std::array<float, 12>> rows;
  std::uint64_t frame = UINT64_MAX;
};

// Per-view constant buffers of the tessellated stages, as (stage, slot) with stage 1 for hull and 2 for domain. The
// engine's view setup writes them and binds each one whole.
constexpr std::array<std::pair<std::size_t, UINT>, 2> PER_VIEW_STAGE_SLOTS = {{{1u, 4u}, {2u, 5u}}};

// A view family's view buffers in one frame, copied into add-on buffers.
// - VS b1 of its view. The motion shaders read the view-projection rows, and replays bind the whole buffer.
// - That view's PreViewTranslation.
// - The per-view buffers of the tessellated stages (PER_VIEW_STAGE_SLOTS).
// With the engine hooks, the values are the ones the engine's view setup wrote for the family's first draw into the
// main depth.
// Without the hooks, the family 0 view comes from the engine's upload of a draw's VS b1, or DS b5 with the same
// view-projection rows. It has a player view's jitter but no translation or stage buffers.
struct FamilyView {
  std::uint64_t frame = UINT64_MAX;
  std::array<float, 3> translation = {};
  ID3D11Buffer* view = nullptr;
  std::array<std::uint64_t, PER_VIEW_STAGE_SLOTS.size()> stage_frames = {UINT64_MAX, UINT64_MAX};
  std::array<ID3D11Buffer*, PER_VIEW_STAGE_SLOTS.size()> stage_views = {};
};

// Expression cache values of a material render proxy for one shader stage, as one material Set uploaded them in a
// player render. Scalars and vectors are packed four floats per element, as the stage's binding entries read them.
struct MaterialValues {
  std::uint64_t frame = UINT64_MAX;
  // The shader map that the proxy resolved to at the Set. Its binding entries index the values.
  std::uintptr_t shader_map = 0u;
  std::vector<float> scalars;
  std::vector<float> vectors;
};

// An Ocean draw (Waves or Skirt) in a player render: its vertex shader's b0 as the engine's RHI held it at the draw,
// written by SetParameters, and the PreViewTranslation of the view passed to SetParameters.
struct OceanDraw {
  std::uint64_t frame = UINT64_MAX;
  std::array<float, 3> translation = {};
  std::vector<float> constants;
};

// Whether a material shader map's uniform expression blocks contain a Time or RealTime expression, or a
// FlipBookTextureParameter. The blocks are vertex (0), hull (1) and domain (2).
// The result comes from the shader map and those blocks' vector and scalar arrays. A material at a reused address with
// different arrays is read again.
struct MaterialTimeReads {
  std::uint64_t frame = UINT64_MAX;
  // Writer stamps of the FMaterial and its shader map at the walk, and the player render of the walk. A newer stamp, or
  // one from the walk's own render, forces a new walk. This catches a shader map freed and reallocated at the same
  // address.
  std::array<std::uint64_t, 2> stamps = {UINT64_MAX, UINT64_MAX};
  std::uint64_t walk_frame = 0u;
  const void* shader_map = nullptr;
  std::array<const void*, 6> arrays = {};
  std::array<bool, 3> reads_time = {};
  std::array<bool, 3> reads_flip_book = {};
};

// A material SetMesh parameter's value, as a scene info's SetMesh calls wrote it to the stages' RHI copies in a player
// render (at most 16 bytes).
struct MeshParameterValue {
  std::uint64_t frame = UINT64_MAX;
  // The render's first write, and the number of leading bytes that all later writes of the render matched.
  std::array<float, 4> values = {};
  std::uint16_t agreed_bytes = 0u;
  // The mesh element of every write in the render, or 0 when several elements wrote it.
  std::uintptr_t mesh = 0u;
};

// A scene's wind-source list at a player render: each source's address and its 0x30 bytes, in list order.
struct WindSourceList {
  std::uint64_t frame = UINT64_MAX;
  std::vector<std::byte> bytes;
};

// An interactive foliage proxy's impulse (3 floats) and rotation (4 floats), saved before its first update command
// after a player render. The frame is the player render that the command preceded.
struct FoliageBeforeUpdate {
  std::uint64_t frame = UINT64_MAX;
  std::array<float, 7> values = {};
};

// An engine event count, read at the start of a player render.
struct CountAtPlayerRender {
  std::uint64_t frame = UINT64_MAX;
  std::uint64_t count = 0u;
};

// An engine color's bytes, read at the start of a player render.
struct ColorAtPlayerRender {
  std::uint64_t frame = UINT64_MAX;
  std::array<std::uint32_t, 4> color = {};
};

// World time and real time (as raw bits) of the player renderer's view family, at the start of a player render.
struct TimesAtPlayerRender {
  std::uint64_t frame = UINT64_MAX;
  std::array<std::uint32_t, 2> times = {};
};

// The view origin read by the LOD fade in the player view's material SetMesh calls. Cached at the first call of a
// player render.
struct ViewOriginAtPlayerRender {
  std::uint64_t frame = UINT64_MAX;
  std::array<float, 3> origin = {};
};

// The rope class whose fill recorded a render data's point keys.
// - RRope's leaf tree. RSimpleRope's node array and its spooled replacement.
// - RRope2's simple, sphere and capsule chains and its base anchors.
// - CONNECTIONS_ONLY: an RRope2 refresh whose points come only from its end connections.
// - CARRIED_POINTS: a refresh that reused the previous refresh's points because it had no physics updater.
// - UNHOOKED_CALCULATION: points written by a calculation that is not hooked.
// - NONE: no fill record.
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

// Why a player-view rope draw keeps the mask when its proxy did not draw that build last render.
// - NEW_KEY: the previous build lacks a point key.
// - UNMAPPED: the points are not mapped. Causes are no fill record, a capsule chain, carried or unhooked RRope2 points,
//   ends that share one point, or spooled or refreshed points that the hooks could not identify.
// - RESTRUCTURED: a leaf tree was reversed, joined or split since its previous fill.
// - FREED_KEY: a key was freed since the previous build's fill.
// - NO_PREVIOUS_BUILD: last render drew no previous build of the proxy.
// - SKIPPED_SEGMENT: an interpolated ring lies between points that were not consecutive in the previous build.
// - OTHER: any other reason.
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

// Identifies a render point by what its fill read: a leaf's end, a node, the end attached to an attach component, or a
// base physics anchor. It can also be an RRope2 end connection's point on the render updater, either appended, written
// over the end point, or one of the two points of a rope built from the connections alone.
// A render offset may have moved the point. The spooled effect's second copy of a one-point rope is tagged. A spooled
// sub-point between the segment's first point and this one stores the bits of the segment step and its t. Step bits of
// 0 mean it is not a sub-point.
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

// Record of the fill that built a render data.
// - Its serial (shared with frees and restructures) and the player render it ran in.
// - For a leaf tree fill, its component and that component's latest restructure serial at the fill (0 for none).
// - Its class, the miss reason when its points are not mapped, and one key per render point.
struct RopeFill {
  std::uint64_t serial = 0u;
  std::uint64_t render = 0u;
  std::uintptr_t leaf_tree_component = 0u;
  std::uint64_t restructure = 0u;
  RopeClass rope_class = RopeClass::NONE;
  std::optional<RopeRebuildMiss> miss;
  std::vector<RopePointKey> keys;
};

// A ring that a rope rebuild appended to its mesh builder, either at a point or interpolated at t between point - 1 and
// point. Stores the rotation and position it was built from and its vertices in the builder.
struct RopeRing {
  bool interpolated = false;
  std::uint32_t point = 0u;
  float t = 0.0f;
  std::array<float, 4> rotation = {};
  std::array<float, 3> position = {};
  std::uint32_t first_vertex = 0u;
  std::uint32_t vertex_count = 0u;
};

// One build of a rope proxy.
// - The proxy's interpolation scale and the render data's points at the rebuild, with the fill's record.
// - The rings the rebuild made, and how many of them were at a point.
// - Each point's index in the previous build, or the miss reason when its draws have no last-frame shape.
// - The mesh builder's vertices at last frame's positions, once a draw has computed them.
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

// Mesh builds of a rope proxy. The build number increases at each draw call that rebuilds the mesh builder.
// The drawn builds are indexed by frame parity and record what its player-view draws used in a player render (mixed for
// more than one). The last two builds are kept by build parity.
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

// Source of the uploaded previous rope vertices: the player render, proxy and build.
struct RopeVerticesSource {
  std::uint64_t frame = UINT64_MAX;
  std::uintptr_t proxy = 0u;
  std::uint64_t build = 0u;
  bool operator==(const RopeVerticesSource&) const = default;
};

// A proxy's stage values in a player render, as the engine's evaluation computes them at the previous player render's
// times.
struct LastTimesValues {
  std::uint64_t frame = UINT64_MAX;
  std::shared_ptr<const MaterialValues> values;
};

// How a SetMesh parameter with no value from last render got one, or why it got none. The sources are:
// - This render's value, when the engine's inputs for it are unchanged.
// - The interactive foliage values saved before their update.
// - The bounds saved before the transform update.
// - The LOD fade computed from last render's view origin.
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

// Slot 10 constants that a depth priority group's base pass fill left in the engine's global during a player render.
struct GroupConstants {
  std::uint64_t frame = UINT64_MAX;
  std::vector<float> values;
  // Set when the render's fills of the group for other views left different values.
  bool ambiguous = false;
};

// The engine-set constants of a primitive section, as the engine's RHI held them at its first player-view draw of a
// frame. Indexed by frame parity, then by stage * 16 + slot, up to the number of rows the shader declares.
struct RecordedConstants {
  std::array<std::unordered_map<std::uint32_t, std::vector<float>>, 2> rows;
  std::array<std::uint64_t, 2> frames = {UINT64_MAX, UINT64_MAX};
  // For a primitive section, the record identifier of its index buffer (0 for none). Another buffer may reuse the same
  // address.
  std::array<std::uint64_t, 2> index_lifetimes = {};
  // Engine objects in the section's key: the scene info and the index buffer.
  std::array<KeyedObjectPart, 2> listed_under = {};
};

// A primitive's LocalToWorld before the engine's transform update or re-attach this frame, which is the transform it
// was last drawn with. Empty for a re-attach whose component was removed before the last player render.
struct ProxyTransform {
  std::optional<std::array<float, 16>> before;
  std::uint64_t frame = UINT64_MAX;
  // A re-attach added the scene info since the last player render.
  bool added = false;
  // For a transform update, the scene info's bounds before it, which last frame's material SetMesh read. They are the
  // origin and sphere radius (ObjectWorldPositionAndRadius) and the box extent.
  struct BoundsBefore {
    std::array<float, 4> position_and_radius = {};
    std::array<float, 3> extent = {};
  };
  std::optional<BoundsBefore> bounds_before;
};

// A mesh particle's LocalToWorld at its last draw in a frame, as the engine's vertex factory uploaded it. It is
// translated by the view's PreViewTranslation.
struct DrawnTransform {
  std::uint64_t frame = UINT64_MAX;
  // Serial of the slot's last PreSpawn at the draw. Identifies the particle in the slot.
  std::uint64_t spawn = 0u;
  std::array<float, 16> uploaded = {};
};
struct PoolUpdate {
  std::uint64_t serial = 0u;
  std::vector<std::byte> records;
  std::vector<std::uint32_t> ids;
  std::vector<std::uint64_t> adds;
};

// This frame's instances of a pool or CPU-instanced mesh emitter, as they looked last frame.
// - Each instance has last frame's record of the same particle, or this frame's record and the unpaired flag when there
//   is none.
// - The ZOffset is last frame's ([data+0x188] for pools, 0 for RenderInstanced 0xA5D2C0). The engine added it to the
//   view's PreViewTranslation z around the draw.
struct PoolLastFrame {
  std::vector<std::byte> records;
  std::vector<bool> unpaired;
  float z_offset = 0.f;
};

// Snapshot of a CPU-instanced mesh emitter (RenderInstanced 0xA5D2C0), captured at RHIUnlockVertexBuffer. It holds the
// 64-byte instance records written to the dynamic instance buffer and a (slot, PreSpawn serial) key per instance.
// Both arrays use unique_ptr so that construction and moves never allocate a Debug vector proxy in a noexcept function.
struct CpuInstancedSnapshot {
  std::unique_ptr<std::byte[]> records;
  std::size_t record_bytes = 0u;
  std::unique_ptr<std::pair<std::uint16_t, std::uint64_t>[]> keys;
  std::size_t count = 0u;
};

// Why a moving draw with no cached last frame got none from the engine's data either (Debug log).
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

// One version of an engine-written buffer, as a player render drew it. Holds its bytes when they were copied, and the
// morph rebuild's inputs when a morph rebuild wrote it. Mixed is set when that render drew two versions.
struct DrawnVersion {
  std::uint64_t frame = UINT64_MAX;
  std::uint64_t version = 0u;
  std::shared_ptr<const std::vector<std::byte>> bytes;
  bool mixed = false;
  std::shared_ptr<const MorphInputs> morph_inputs;
  // The offset and stride of its first draw, and whether another draw used a different binding.
  std::pair<std::uint32_t, std::uint32_t> binding = {};
  bool several_bindings = false;
};

// A player render's binds of an engine-written buffer through unknown input layouts: the version of the first bind, and
// whether another bind used a different version.
struct UnknownLayoutBinds {
  std::uint64_t frame = UINT64_MAX;
  std::uint64_t version = 0u;
  bool mixed = false;
};

// A vertex or index buffer that the engine's RHI locked for writing or that a draw read.
struct EngineWrittenBuffer {
  // Unique identifier of the record. A new buffer at a destroyed buffer's address gets a new one.
  std::uint64_t lifetime = 0u;
  // Incremented by each unlock.
  std::uint64_t version = 0u;
  // Player render of the last unlock.
  std::uint64_t written_render = UINT64_MAX;
  // Return address of the lock that wrote the current version.
  std::uintptr_t writer = 0u;
  // Whether the buffer has DYNAMIC usage, so locks map it.
  bool dynamic = false;
  // Block, range and return address of the open lock.
  const std::byte* locked = nullptr;
  std::uint32_t locked_offset = 0u;
  std::uint32_t locked_size = 0u;
  std::uintptr_t locked_writer = 0u;
  std::uint32_t byte_width = 0u;
  // All bytes of the current version, when copied.
  std::shared_ptr<const std::vector<std::byte>> bytes;
  // Morph targets and weights that the engine's morph delta rebuild read, when it wrote the current version.
  std::shared_ptr<const MorphInputs> morph_inputs;
  // The version drawn by each of the last two player renders.
  std::array<DrawnVersion, 2> drawn = {};
  // Binds in each of the last two player renders through unknown input layouts, at a binding that may be read.
  std::array<UnknownLayoutBinds, 2> unknown_layout_binds = {};
};

// An add-on copy of one version of an engine-written vertex buffer. Replays bind it in place of the original.
struct ReplayedStream {
  ID3D11Buffer* copy = nullptr;
  std::uint64_t version = 0u;
};

// A constant buffer's values from the last full CPU upload, and the frame of that upload.
struct UploadedConstants {
  std::vector<float> values;
  std::uint64_t frame = UINT64_MAX;
};

// Why a draw got no motion, mask or replay, or a frame got no resolve. The game's draw or scene is left unchanged.
//
// Engine calls whose draws come after the scene fog: RenderDPGEnd's calls after its lighting-only runner call for depth
// priority group 1, and the group begin and RenderDPGEnd calls of groups 2-5.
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

// A skip's text for the debug log, and the shader stage named with its first case (null for none). Logging the first
// case is disabled for skips that nearly every draw takes.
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

// Material values read by the draws of one material proxy, stage and pass in each player render, by frame parity. They
// are cached per scene info and per proxy.
// Each is the stage's last Set of the proxy before the render's last such draw. It is null when that Set evaluated into
// a temporary instead of the proxy's cache, and ambiguous when the render's draws read different values.
struct DrawnMaterialValues {
  std::uintptr_t proxy = 0u;
  std::size_t stage = 0u;
  std::optional<MeshPass> pass;
  std::array<std::uint64_t, 2> frames = {UINT64_MAX, UINT64_MAX};
  std::array<std::shared_ptr<const MaterialValues>, 2> values;
  std::array<bool, 2> ambiguous = {};
  // Whether the proxy was long-lived at the entry's first draw, with its last render stored in the proxy record. Such
  // an entry ends only when the proxy is released.
  bool kept_proxy = false;
};

// Last render's material values of each long-lived material render proxy, by proxy, read by draws of any scene info.
// Long-lived proxies are MaterialInstanceConstant and MaterialInstanceTimeVarying resources and UMaterial default
// instances.
// The render thread writes and reads them. Releasing the proxy, on the game thread for these kinds, erases both proxy
// maps.
struct ProxyMaterialRecords {
  std::shared_mutex mutex;
  std::unordered_map<std::uintptr_t, std::vector<DrawnMaterialValues>> records;
  // The player render of each MaterialInstance resource's last parameter or parent command.
  std::unordered_map<std::uintptr_t, std::uint64_t> written_renders;
  // By address of an FMaterial, shader map or MaterialInstance, the player render of the last entry or return of a
  // function that changes what a proxy resolves to. Written on the threads that run those functions.
  std::unordered_map<std::uintptr_t, std::uint64_t> resolution_stamps;
};

// Whether every input of a proxy's stage values is unchanged since the last player render, or the first one that may
// have changed.
enum class UnchangedMaterial : std::uint8_t {
  UNCHANGED,
  // Only the render context's times changed. The stage reads Time or RealTime, or the chain holds a
  // MaterialInstanceTimeVarying over-time curve.
  TIME_ONLY,
  // The stage's time reads were not determined this render.
  TIME_READS_UNREAD,
  // An expression reads a flipbook.
  READS_FLIP_BOOK,
  // Rendering was not threaded through both renders.
  RENDERING_NOT_THREADED,
  // A function that changes what the proxy resolves to is running, or stamped an object that GetMaterial reads this
  // render or last.
  RESOLUTION_WRITTEN,
  // The engine's selection colors are on, or its unselected color changed (the color parameter of a default instance).
  SELECTION_COLORS,
  // A parameter or parent command ran on a MaterialInstance resource of the chain.
  INSTANCE_WRITTEN,
  // The chain contains another kind of proxy.
  OTHER_PROXY_KIND,
  // Only the times changed, and the values were evaluated at last render's times.
  EVALUATED_AT_LAST_TIMES,
  // Only the times changed, but the Set's context does not use this render's times.
  SET_NOT_AT_RENDER_TIMES,
  // Only the times changed, but last render's times were not recorded.
  LAST_TIMES_NOT_RECORDED,
  COUNT,
};
constexpr std::array<const char*, static_cast<std::size_t>(UnchangedMaterial::COUNT)> UNCHANGED_MATERIAL_NAMES = {
    "this render's values taken", "only the times changed", "time reads not taken this render", "reads a flipbook", "rendering not threaded through both renders",
    "material resolution writer running or run this or last render", "selection colors on or unselected color changed", "MaterialInstance written",
    "other proxy kind in the chain", "evaluated at last render's times", "Set's times not this render's", "last render's times not recorded"};

// Why ShaderAnimatedDraw returned its result. The result also holds three values:
// - The stage that decided it (3 for none).
// - The stages whose expressions read Time or RealTime (bits 0-2).
// - The stages whose SetMesh binds a wind or foliage parameter this render (bits 0-2).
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


constexpr std::array<std::string_view, static_cast<std::size_t>(MeshPass::COUNT)> MESH_PASS_NAMES = {
    "base", "base with fog density", "depth only", "velocity", "shadow depth", "modulated shadow", "dynamic light", "distortion", "fog", "editor"};

// BatmanAC.exe's SetMeshRenderState(view, scene info, mesh element, back-face index, entry), shared by every drawing
// policy and FMeshDrawingPolicy. __thiscall with five stack arguments (ret 14h).
using MeshRenderStateFunction = std::uintptr_t(__thiscall*)(void*, void*, void*, void*, std::uint32_t, void*);

// Parts of a moving draw's key, in mixing order.
using DrawKeyParts = std::array<std::uint64_t, 19>;

// The kind of scene render in a FSceneRenderer::Render call: the player's view family, the extra family that the
// viewport client draws before it, or one the engine builds elsewhere (scene captures).
enum class SceneRender : std::uint8_t {
  NONE,
  PLAYER,
  EXTRA_FAMILY,
  CAPTURE,
};

// Render-thread state of the upscaling pass.

// The instanced translation parameter of a particle instanced mesh vertex shader, as the engine's Set passes it to the
// RHI: VS constant slot, byte offset and size (at most 12 bytes, 0 when the engine writes none). Conflicting is set
// when a Set passed different values for the same D3D shader.
struct InstancedTranslationParameter {
  std::uint16_t slot = 0u;
  std::uint16_t offset = 0u;
  std::uint16_t size = 0u;
  bool conflicting = false;
};

// The stream-out route of a rigid or shader-animated mesh. WITH_OBJECT_ROWS uses this frame's object constants (VS b7).
// ANIMATED_IN_ORDER is shader-animated without them and is drawn in order.
enum class MeshRoute : std::uint8_t {
  NONE,
  WITH_OBJECT_ROWS,
  ANIMATED_IN_ORDER,
};

// How MarkCharacter classified a moving draw, from the engine's setup of its mesh element and the bound pipeline. Also
// stores what was found when pairing it with last frame.
struct MarkedDraw {
  std::uint32_t vertex_shader = 0u;
  std::uint32_t hull_shader_hash = 0u;
  std::uint32_t domain_shader_hash = 0u;
  bool tessellated = false;
  bool skinned = false;
  // Whether the draw uses a sprite, beam, trail or lens flare vertex factory.
  bool particle_sprites = false;
  bool mesh_particle = false;
  // A mesh particle whose emitter has spawn serials: the emitter's slot and the particle in it.
  bool particle_setup = false;
  std::uint64_t particle_slot = 0u;
  std::uint64_t particle_element = 0u;
  // A draw of the sprite fill's quads that has its emitter data's record: the emitter instance and each slot's spawn
  // serial.
  std::uintptr_t sprite_instance = 0u;
  std::shared_ptr<const std::vector<std::uint64_t>> sprite_spawns;
  bool sprite_quads = false;
  bool instanced_emitter = false;
  bool reads_object_transform = false;
  std::uint16_t vertex_constant_slots = 0u;
  // Number of rows each stage's shader declares per slot.
  std::array<std::array<std::uint16_t, VERTEX_CONSTANT_SLOTS>, 3> declared_rows = {};
  ID3D11GeometryShader* stream_out_shader = nullptr;
  std::uint32_t position_register = UINT32_MAX;
  std::uint32_t domain_position_register = UINT32_MAX;
  bool shader_animated = false;
  MeshRoute mesh_route = MeshRoute::NONE;
  // False for a CPU-built pass without depth writes. It keeps its place in the draw order but marks nothing.
  bool draws_depth = true;
  bool cpu_built = false;
  const ProxyTransform* moved_transform = nullptr;
  bool added_since_last_render = false;
  bool shown_nowhere_last_frame = false;
  bool apex_chunks = false;
  bool player_view_rope_draw = false;
  // The draw call draws exactly the build that the proxy drew in the player's view last render. The engine copied that
  // build's vertices and indices unchanged into this draw's buffers, so they hold last frame's shape.
  bool cached_rope_build = false;
  // The draw call draws a build that the proxy did not draw last render. If last render drew only the preceding build,
  // and its points hold every key of this one, this build's vertices are rebuilt at last frame's positions. Otherwise
  // the miss records why the draw keeps the mask.
  bool rope_rebuild_draw = false;
  const std::vector<std::byte>* rebuilt_rope_vertices = nullptr;
  std::optional<RopeRebuildMiss> rope_rebuild_miss;
  bool replays_rope_build = false;
  const VelocityPipeline* velocity_pipeline = nullptr;
  bool draws_velocity = false;
  bool physx_pool = false;
  bool cpu_instanced = false;
  bool pool_instanced = false;
  bool captures = false;
  // Whether the engine set up the captured draw's mesh element: its material parameters and its mesh LocalToWorld.
  bool material_setup = false;
  bool mesh_transform_setup = false;
  std::uintptr_t scene_info = 0u;
  std::uintptr_t material = 0u;
  // Instanced draw of a pool or CPU-instanced emitter.
  // - The slot of the engine's instance buffer, and whether the engine draws one instance per record there.
  // - The shader's instanced translation parameter.
  // - For a CPU-instanced emitter, its last frame.
  std::optional<UINT> pool_instance_slot;
  bool pool_instance_stream = false;
  std::optional<InstancedTranslationParameter> pool_translation;
  std::shared_ptr<const PoolLastFrame> cpu_last_frame;
  // A sprite draw's quads with their particles as last render drew them, the quads it did not draw, and last render's
  // VS b0.
  std::vector<std::byte> sprite_previous_vertices;
  std::vector<bool> sprite_unpaired;
  const std::vector<float>* sprite_previous_constants = nullptr;
  // Zeros for the streamed positions of the longest run of instances or quads without a last-frame record.
  std::vector<std::byte> unpaired_zeros;
};

}  // namespace batmanac::upscaling
