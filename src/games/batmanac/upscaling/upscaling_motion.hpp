/*
 * Copyright (C) 2026 RenoDX contributors
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <d3d11.h>
#include <Windows.h>

#include <algorithm>
#include <array>
#include <cfloat>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <iterator>
#include <mutex>
#include <shared_mutex>
#include <string_view>
#include <utility>
#include <vector>

#include <embed/shaders.h>
#include <include/reshade.hpp>

#include "../../../utils/state.hpp"
#include "../shared.h"
#include "./host_link.hpp"
#include "./upscaling_state.hpp"

// Per-object motion: moving draws stream out their positions; one pass per frame draws the batched motion before
// the upscaler reads it, and a tessellated draw draws its own.
namespace batmanac::upscaling {

// Forgets the batched motion: drawn, or dropped with a frame that never reached the upscaler.
static void ResetMotionBatch() {
  for (IUnknown* object : std::initializer_list<IUnknown*>{resolve_state.batch_view, resolve_state.batch_previous_view}) {
    if (object != nullptr) {
      object->Release();
    }
  }
  resolve_state.batch_view = nullptr;
  resolve_state.batch_previous_view = nullptr;
  resolve_state.mask_positions_used = 0u;
  for (const MotionBatch& batch : resolve_state.motion_batches) {
    batch.depth_view->Release();
    if (batch.rasterizer_state != nullptr) {
      batch.rasterizer_state->Release();
    }
    for (const MotionObject& object : batch.objects) {
      object.current->Release();
      if (object.previous != nullptr) {
        object.previous->Release();
      }
    }
  }
  resolve_state.motion_batches.clear();
}

// Draws the frame's batched motion and masks into the mask, motion and depth targets wherever a streamed-out triangle is
// the depth's surface, then restores the game's state. Drawn last, a later draw in front of a moving one hides its
// motion or mask.
static void DrawBatchedMotion(ID3D11DeviceContext* context) {
  if (resolve_state.motion_batches.empty()) return;
  std::array<ID3D11RenderTargetView*, D3D11_SIMULTANEOUS_RENDER_TARGET_COUNT> saved_render_targets = {};
  ID3D11DepthStencilView* saved_depth_view = nullptr;
  context->OMGetRenderTargets(static_cast<UINT>(saved_render_targets.size()), saved_render_targets.data(), &saved_depth_view);
  ID3D11DepthStencilState* saved_depth_state = nullptr;
  UINT saved_stencil_ref = 0u;
  context->OMGetDepthStencilState(&saved_depth_state, &saved_stencil_ref);
  ID3D11BlendState* saved_blend_state = nullptr;
  std::array<float, 4> saved_blend_factor = {};
  UINT saved_sample_mask = 0u;
  context->OMGetBlendState(&saved_blend_state, saved_blend_factor.data(), &saved_sample_mask);
  ID3D11RasterizerState* saved_rasterizer_state = nullptr;
  context->RSGetState(&saved_rasterizer_state);
  std::array<D3D11_VIEWPORT, D3D11_VIEWPORT_AND_SCISSORRECT_OBJECT_COUNT_PER_PIPELINE> saved_viewports = {};
  UINT saved_viewport_count = static_cast<UINT>(saved_viewports.size());
  context->RSGetViewports(&saved_viewport_count, saved_viewports.data());
  ID3D11InputLayout* saved_input_layout = nullptr;
  context->IAGetInputLayout(&saved_input_layout);
  std::array<ID3D11Buffer*, 2> saved_vertex_buffers = {};
  std::array<UINT, 2> saved_strides = {};
  std::array<UINT, 2> saved_offsets = {};
  context->IAGetVertexBuffers(0u, 2u, saved_vertex_buffers.data(), saved_strides.data(), saved_offsets.data());
  D3D11_PRIMITIVE_TOPOLOGY saved_topology = D3D11_PRIMITIVE_TOPOLOGY_UNDEFINED;
  context->IAGetPrimitiveTopology(&saved_topology);
  ID3D11VertexShader* saved_vertex_shader = nullptr;
  context->VSGetShader(&saved_vertex_shader, nullptr, nullptr);
  ID3D11HullShader* saved_hull_shader = nullptr;
  context->HSGetShader(&saved_hull_shader, nullptr, nullptr);
  ID3D11DomainShader* saved_domain_shader = nullptr;
  context->DSGetShader(&saved_domain_shader, nullptr, nullptr);
  ID3D11GeometryShader* saved_geometry_shader = nullptr;
  context->GSGetShader(&saved_geometry_shader, nullptr, nullptr);
  ID3D11PixelShader* saved_pixel_shader = nullptr;
  context->PSGetShader(&saved_pixel_shader, nullptr, nullptr);
  ID3D11Buffer* saved_constants_b1 = nullptr;
  context->VSGetConstantBuffers(1u, 1u, &saved_constants_b1);
  ID3D11Buffer* saved_constants_b11 = nullptr;
  context->VSGetConstantBuffers(11u, 1u, &saved_constants_b11);

  const std::array<ID3D11RenderTargetView*, 3> character_targets = {resolve_state.character_mask_rtv, resolve_state.character_motion_rtv, resolve_state.character_depth_rtv};
  // Binds the character targets with a read-only view of the given depth; false when none can be made.
  auto bind_read_only_depth = [&](ID3D11DepthStencilView* depth_view) {
    ID3D11Resource* depth_resource = nullptr;
    depth_view->GetResource(&depth_resource);
    D3D11_DEPTH_STENCIL_VIEW_DESC read_only_desc = {};
    depth_view->GetDesc(&read_only_desc);
    read_only_desc.Flags = D3D11_DSV_READ_ONLY_DEPTH;
    if (read_only_desc.Format == DXGI_FORMAT_D24_UNORM_S8_UINT || read_only_desc.Format == DXGI_FORMAT_D32_FLOAT_S8X24_UINT) {
      read_only_desc.Flags |= D3D11_DSV_READ_ONLY_STENCIL;
    }
    if (resolve_state.read_only_depth_view != nullptr) {
      ID3D11Resource* kept_resource = nullptr;
      resolve_state.read_only_depth_view->GetResource(&kept_resource);
      D3D11_DEPTH_STENCIL_VIEW_DESC kept_desc = {};
      resolve_state.read_only_depth_view->GetDesc(&kept_desc);
      if (kept_resource != depth_resource || std::memcmp(&kept_desc, &read_only_desc, sizeof(kept_desc)) != 0) {
        resolve_state.read_only_depth_view->Release();
        resolve_state.read_only_depth_view = nullptr;
      }
      kept_resource->Release();
    }
    if (resolve_state.read_only_depth_view == nullptr) {
      ID3D11Device* device = nullptr;
      context->GetDevice(&device);
      if (const HRESULT result = device->CreateDepthStencilView(depth_resource, &read_only_desc, &resolve_state.read_only_depth_view);
          FAILED(result)) {
        WarnOnce("cannot create a read-only depth view; moving objects drawn into that depth keep the camera's motion", result);
      }
      device->Release();
    }
    depth_resource->Release();
    // Binding the game's writable view instead would unbind the depth wherever the game reads it as a texture.
    if (resolve_state.read_only_depth_view == nullptr) return false;
    context->OMSetRenderTargets(static_cast<UINT>(character_targets.size()), character_targets.data(), resolve_state.read_only_depth_view);
    return true;
  };

  context->OMSetDepthStencilState(resolve_state.character_mask_depth_state, 0u);
  context->OMSetBlendState(nullptr, nullptr, 0xFFFFFFFFu);
  constexpr std::array<UINT, 2> POSITION_STRIDES = {sizeof(float) * 4u, sizeof(float) * 4u};
  constexpr std::array<UINT, 2> POSITION_OFFSETS = {0u, 0u};
  context->IASetInputLayout(resolve_state.motion_input_layout);
  context->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
  context->VSSetShader(resolve_state.motion_vertex_shader, nullptr, 0u);
  context->HSSetShader(nullptr, nullptr, 0u);
  context->DSSetShader(nullptr, nullptr, 0u);
  context->GSSetShader(nullptr, nullptr, 0u);
  context->VSSetConstantBuffers(1u, 1u, &resolve_state.batch_view);
  context->VSSetConstantBuffers(11u, 1u, &resolve_state.batch_previous_view);
  ID3D11DepthStencilView* bound_depth_view = nullptr;
  // Draws without last frame's positions mark their mask and depth without motion, first, so motion drawn at the same
  // depth wins.
  for (const bool masks : {true, false}) {
    context->PSSetShader(masks ? resolve_state.batched_mask_shader : resolve_state.motion_pixel_shader, nullptr, 0u);
    for (const MotionBatch& batch : resolve_state.motion_batches) {
      if (std::none_of(batch.objects.begin(), batch.objects.end(), [&](const MotionObject& object) { return (object.previous == nullptr) == masks; })) continue;
      if (batch.depth_view != bound_depth_view) {
        if (!bind_read_only_depth(batch.depth_view)) continue;
        bound_depth_view = batch.depth_view;
      }
      context->RSSetState(batch.rasterizer_state);
      context->RSSetViewports(1u, &batch.viewport);
      for (const MotionObject& object : batch.objects) {
        if ((object.previous == nullptr) != masks) continue;
        const std::array<ID3D11Buffer*, 2> positions = {object.current, (masks ? object.current : object.previous)};
        context->IASetVertexBuffers(0u, 2u, positions.data(), POSITION_STRIDES.data(), POSITION_OFFSETS.data());
        // The vertex count is what this frame's stream-out wrote into the buffer in slot 0.
        context->DrawAuto();
      }
    }
  }
  context->OMSetRenderTargets(static_cast<UINT>(saved_render_targets.size()), saved_render_targets.data(), saved_depth_view);
  context->OMSetDepthStencilState(saved_depth_state, saved_stencil_ref);
  context->OMSetBlendState(saved_blend_state, saved_blend_factor.data(), saved_sample_mask);
  context->RSSetState(saved_rasterizer_state);
  context->RSSetViewports(saved_viewport_count, saved_viewports.data());
  context->IASetInputLayout(saved_input_layout);
  context->IASetVertexBuffers(0u, 2u, saved_vertex_buffers.data(), saved_strides.data(), saved_offsets.data());
  context->IASetPrimitiveTopology(saved_topology);
  context->VSSetShader(saved_vertex_shader, nullptr, 0u);
  context->HSSetShader(saved_hull_shader, nullptr, 0u);
  context->DSSetShader(saved_domain_shader, nullptr, 0u);
  context->GSSetShader(saved_geometry_shader, nullptr, 0u);
  context->PSSetShader(saved_pixel_shader, nullptr, 0u);
  context->VSSetConstantBuffers(1u, 1u, &saved_constants_b1);
  context->VSSetConstantBuffers(11u, 1u, &saved_constants_b11);
  for (IUnknown* saved : std::initializer_list<IUnknown*>{saved_depth_view, saved_depth_state, saved_blend_state, saved_rasterizer_state, saved_input_layout,
                                                          saved_vertex_buffers[0], saved_vertex_buffers[1], saved_vertex_shader, saved_hull_shader,
                                                          saved_domain_shader, saved_geometry_shader, saved_pixel_shader,
                                                          saved_constants_b1, saved_constants_b11}) {
    if (saved != nullptr) {
      saved->Release();
    }
  }
  for (ID3D11RenderTargetView* render_target : saved_render_targets) {
    if (render_target != nullptr) {
      render_target->Release();
    }
  }
  ResetMotionBatch();
}

static void ReleaseCharacterTargets() {
  auto release = [](auto** object) {
    if (*object != nullptr) {
      (*object)->Release();
      *object = nullptr;
    }
  };
  release(&resolve_state.character_mask_depth_state);
  release(&resolve_state.character_mask_shader);
  release(&resolve_state.batched_mask_shader);
  release(&resolve_state.character_mask_srv);
  release(&resolve_state.character_mask_rtv);
  release(&resolve_state.character_mask);
  release(&resolve_state.character_motion_srv);
  release(&resolve_state.character_motion_rtv);
  release(&resolve_state.character_motion);
  release(&resolve_state.character_depth_srv);
  release(&resolve_state.character_depth_rtv);
  release(&resolve_state.character_depth);
  release(&resolve_state.motion_vertex_shader);
  release(&resolve_state.motion_pixel_shader);
  release(&resolve_state.motion_input_layout);
  release(&resolve_state.tessellation_factors_srv);
  release(&resolve_state.tessellation_factors_rtv);
  release(&resolve_state.tessellation_factors);
  release(&resolve_state.factor_geometry_shader);
  release(&resolve_state.factor_pixel_shader);
  release(&resolve_state.read_only_depth_view);
  release(&resolve_state.view_copies[0]);
  release(&resolve_state.view_copies[1]);
  resolve_state.view_copy_frames = {UINT64_MAX, UINT64_MAX};
  for (ID3D11Buffer*& positions : resolve_state.mask_positions) {
    release(&positions);
  }
  resolve_state.mask_positions.clear();
  ResetMotionBatch();
}

// BatmanAC.exe's DrawRichMesh(PDI, Mesh, three colors, PrimitiveSceneInfo, bSelected, unknown): moving meshes of scene
// objects are drawn inside it, and their scene info tells look-alike meshes apart, which the engine draws in a changing order.
using DrawRichMeshFunction = int(__cdecl*)(void*, void*, void*, void*, void*, void*, std::uint32_t, std::uint32_t);
static DrawRichMeshFunction draw_rich_mesh_trampoline = nullptr;
// The scene info of the DrawRichMesh call in progress on this thread, or null.
static thread_local const void* drawing_scene_info = nullptr;

static int __cdecl OnDrawRichMesh(void* draw_interface, void* mesh, void* wireframe_color, void* level_color, void* property_color, void* scene_info, std::uint32_t selected, std::uint32_t unknown) {
  const void* outer_scene_info = drawing_scene_info;
  drawing_scene_info = scene_info;
  const int result = draw_rich_mesh_trampoline(draw_interface, mesh, wireframe_color, level_color, property_color, scene_info, selected, unknown);
  drawing_scene_info = outer_scene_info;
  return result;
}

// The world-space camera of a view: row-vector view matrix with an orthonormal rotation, so -t * transpose(R).
static std::array<double, 3> CameraPosition(const ViewMatrices& view) {
  const std::array<float, 16>& matrix = view.view_matrix.m;
  std::array<double, 3> camera = {};
  for (int axis = 0; axis < 3; ++axis) {
    camera[axis] = -(static_cast<double>(matrix[12]) * matrix[axis * 4] + static_cast<double>(matrix[13]) * matrix[axis * 4 + 1]
                     + static_cast<double>(matrix[14]) * matrix[axis * 4 + 2]);
  }
  return camera;
}

// Issues a moving draw (skinned, CPU-animated, a moved or shader-animated static mesh) and streams out its positions for
// its motion or mask. True when it issued the draw, so the original is skipped.
// indexed: the draw reads the index buffer. draw_range: index or vertex count, instance count, first index or vertex,
// base vertex.
template <typename IssueDraw>
[[nodiscard]] static bool MarkCharacter(reshade::api::command_list* cmd_list, bool indexed, const std::array<std::uint32_t, 4>& draw_range, const IssueDraw& issue_draw) {
  // Translucent draws (after the fog, or after the upscaler where the fog is missing) carry no motion of their own.
  if (aa_enabled == 0.f || resolve_state.last_fog_frame == resolve_state.frame_index
      || resolve_state.last_resolve_frame == resolve_state.frame_index) return CountSkip(Skip::AFTER_UPSCALER, 0u);
  const std::uint32_t vertex_shader = renodx::utils::state::GetCurrentShaderHash(cmd_list, reshade::api::pipeline_stage::vertex_shader);
  bool skinned = false;
  bool reads_object_transform = false;
  bool animates_vertices = false;
  ID3D11GeometryShader* stream_out_shader = nullptr;
  bool stream_out_pending = false;
  {
    const std::shared_lock lock(motion_shaders.mutex);
    const auto found = motion_shaders.vertex_shaders.find(vertex_shader);
    if (found == motion_shaders.vertex_shaders.end()) return CountSkip(Skip::NOT_MOTION_SHADER, vertex_shader);
    const auto& [hash, shader] = *found;
    skinned = shader.skinned;
    reads_object_transform = shader.reads_object_transform;
    animates_vertices = shader.animates_vertices;
    stream_out_shader = shader.stream_out_shader;
    stream_out_pending = !shader.code.empty();
    // A domain shader whose displacement scrolls animates the surface as a vertex shader's sincos does.
    if (const auto domain = motion_shaders.domain_shaders.find(renodx::utils::state::GetCurrentShaderHash(cmd_list, reshade::api::pipeline_stage::domain_shader));
        domain != motion_shaders.domain_shaders.end()) {
      const auto& [domain_hash, domain_shader] = *domain;
      animates_vertices = animates_vertices || domain_shader.scrolls_displacement;
    }
  }
  auto* context = reinterpret_cast<ID3D11DeviceContext*>(cmd_list->get_native());
  // The frames of a buffer's last two uploads; none for one the CPU never uploaded into.
  auto uploads_of = [](std::uint64_t buffer) {
    const auto found = resolve_state.buffer_uploads.find(buffer);
    if (found == resolve_state.buffer_uploads.end()) return BufferUploads{};
    const auto& [handle, uploads] = *found;
    return uploads;
  };
  // The bound index buffer's address and offset, which identify an indexed draw's mesh; a non-indexed draw ignores the
  // binding the previous draw left.
  auto bound_index_buffer = [&]() {
    std::pair<std::uint64_t, std::uint64_t> bound = {};
    if (indexed) {
      ID3D11Buffer* index_buffer = nullptr;
      DXGI_FORMAT index_format = DXGI_FORMAT_UNKNOWN;
      UINT index_offset = 0u;
      context->IAGetIndexBuffer(&index_buffer, &index_format, &index_offset);
      if (index_buffer != nullptr) {
        bound = {reinterpret_cast<std::uint64_t>(index_buffer), index_offset};
        index_buffer->Release();
      }
    }
    return bound;
  };
  // A static mesh taking the stream-out path: its id plus one, or this value for a shader-animated one without a
  // transform (drawn in order); zero otherwise.
  constexpr std::uint64_t ANIMATED_IN_ORDER = UINT64_MAX;
  std::uint64_t moving_object = 0u;
  // False for a CPU-built pass without depth writes, which keeps its place in the draw order but marks nothing.
  bool draws_depth = true;
  [[maybe_unused]] bool cpu_built = false;
  if (!skinned) {
    // Motion and masks are found in the depth by equal depth.
    auto writes_depth = [&]() {
      ID3D11DepthStencilState* depth_state = nullptr;
      context->OMGetDepthStencilState(&depth_state, nullptr);
      // A null state is the default, which tests and writes depth.
      D3D11_DEPTH_STENCIL_DESC depth_state_desc = {.DepthEnable = TRUE, .DepthWriteMask = D3D11_DEPTH_WRITE_MASK_ALL};
      if (depth_state != nullptr) {
        depth_state->GetDesc(&depth_state_desc);
        depth_state->Release();
      }
      return depth_state_desc.DepthEnable != FALSE && depth_state_desc.DepthWriteMask != D3D11_DEPTH_WRITE_MASK_ZERO;
    };
    std::array<ID3D11Buffer*, CAPTURED_VERTEX_BUFFER_SLOTS> vertex_buffers = {};
    std::array<UINT, CAPTURED_VERTEX_BUFFER_SLOTS> vertex_buffer_offsets = {};
    context->IAGetVertexBuffers(0u, CAPTURED_VERTEX_BUFFER_SLOTS, vertex_buffers.data(), nullptr, vertex_buffer_offsets.data());
    // A CPU-animated mesh: the CPU wrote one of its vertex buffers this frame (a pool hands out fresh buffers too) or twice
    // within the window. Frames between its writes (the game's simulation does not run every rendered frame) keep it, with
    // no motion of its own.
    bool uploaded = false;
    for (ID3D11Buffer* buffer : vertex_buffers) {
      if (buffer != nullptr) {
        const BufferUploads uploads = uploads_of(reinterpret_cast<std::uint64_t>(buffer));
        uploaded = uploaded || uploads.last == resolve_state.frame_index
                   || (uploads.earlier != UINT64_MAX && resolve_state.frame_index - uploads.earlier <= REWRITE_WINDOW);
        buffer->Release();
      }
    }
    cpu_built = uploaded;
    if (!uploaded) {
      // Matched in world space to last frame's of its kind: the same place is the same object still, the nearest within
      // reach the same object moved; two moves in a row route it, as one may only be a mesh come into view. Shader-animated meshes
      // are routed every frame.
      if (!reads_object_transform && !animates_vertices) return CountSkip(Skip::STATIC_SHADER, vertex_shader);
      ID3D11DepthStencilView* object_depth_view = nullptr;
      context->OMGetRenderTargets(0u, nullptr, &object_depth_view);
      if (object_depth_view == nullptr) return CountSkip(Skip::NO_DEPTH, vertex_shader);
      if (resolve_state.static_depth_frame != resolve_state.frame_index || resolve_state.static_depth_view != object_depth_view) {
        ID3D11Resource* object_depth = nullptr;
        object_depth_view->GetResource(&object_depth);
        D3D11_TEXTURE2D_DESC object_depth_desc = {};
        static_cast<ID3D11Texture2D*>(object_depth)->GetDesc(&object_depth_desc);
        object_depth->Release();
        resolve_state.static_depth_view = object_depth_view;
        resolve_state.static_depth_view_main = static_cast<float>(object_depth_desc.Width) == view_queue.render_width
                                               && static_cast<float>(object_depth_desc.Height) == view_queue.render_height && object_depth_desc.SampleDesc.Count == 1u;
        resolve_state.static_depth_frame = resolve_state.frame_index;
      }
      object_depth_view->Release();
      if (!resolve_state.static_depth_view_main) return CountSkip(Skip::OTHER_DEPTH, vertex_shader);
      // A static mesh that writes no depth (a decal) would mark only where it happens to match, and keeps the camera's
      // motion. Checked before matching, so it takes no record from the pass that writes the depth.
      if (!writes_depth()) return CountSkip(Skip::NO_DEPTH_WRITES, vertex_shader);
      const ConstantRows* rows = nullptr;
      if (reads_object_transform) {
        ID3D11Buffer* object_constants = nullptr;
        context->VSGetConstantBuffers(7u, 1u, &object_constants);
        if (object_constants != nullptr) {
          if (const auto found = resolve_state.uploaded_constant_rows.find(reinterpret_cast<std::uint64_t>(object_constants));
              found != resolve_state.uploaded_constant_rows.end()) {
            const auto& [handle, uploaded_rows] = *found;
            if (uploaded_rows.frame == resolve_state.frame_index) {
              rows = &uploaded_rows;
            }
          }
          object_constants->Release();
        }
      }
      if (rows == nullptr) {
        if (!animates_vertices) return CountSkip(Skip::NO_TRANSFORM, vertex_shader);
        moving_object = ANIMATED_IN_ORDER;
      } else {
        const auto [index_buffer, index_offset] = bound_index_buffer();
        // A non-indexed mesh is told apart by its first vertex stream, which stays bound for a static mesh.
        const std::uint64_t mesh_buffer = (indexed ? index_buffer : reinterpret_cast<std::uint64_t>(vertex_buffers[0]));
        const std::uint64_t mesh_offset = (indexed ? index_offset : vertex_buffer_offsets[0]);
        std::uint64_t mesh_key = 14695981039346656037ull;
        for (std::uint64_t value : {static_cast<std::uint64_t>(vertex_shader), mesh_buffer, mesh_offset,
                                    static_cast<std::uint64_t>(draw_range[0]), static_cast<std::uint64_t>(draw_range[2]), static_cast<std::uint64_t>(draw_range[3])}) {
          mesh_key = (mesh_key ^ value) * 1099511628211ull;
        }
        constexpr double SAME_POSITION = 0.01;
        if (resolve_state.static_camera_frame != resolve_state.frame_index) {
          // The view the upscaler will take for this frame.
          ViewMatrices view = resolve_state.previous_view;
          {
            const std::shared_lock lock(view_queue.mutex);
            if (!view_queue.pending_views.empty()) {
              view = view_queue.pending_views[std::min<std::size_t>(view_pairing.position, view_queue.pending_views.size() - 1u)];
            }
          }
          const std::array<double, 3> camera = CameraPosition(view);
          resolve_state.static_camera = camera;
          // The game's float view matrix rounds the recovered camera, and with it a still mesh's position, by a few float
          // steps of the camera's distance from the origin.
          resolve_state.static_same_position = SAME_POSITION + 8.0 * FLT_EPSILON * std::sqrt(camera[0] * camera[0] + camera[1] * camera[1] + camera[2] * camera[2]);
          resolve_state.static_camera_frame = resolve_state.frame_index;
        }
        constexpr double MOVE_REACH = 50.0;
        constexpr std::uint64_t ROUTED_FRAMES = 60u;
        StaticObject object = {};
        const std::array<float, 16>& transform = rows->rows;
        std::copy_n(transform.begin(), object.rotation.size(), object.rotation.begin());
        for (int axis = 0; axis < 3; ++axis) {
          object.translation[axis] = static_cast<double>(transform[12 + axis]) + resolve_state.static_camera[axis];
        }
        auto distance_squared = [&](const StaticObject& earlier) {
          double sum = 0.0;
          for (int axis = 0; axis < 3; ++axis) {
            sum += (earlier.translation[axis] - object.translation[axis]) * (earlier.translation[axis] - object.translation[axis]);
          }
          return sum;
        };
        auto is_same = [&](const StaticObject& earlier) {
          return earlier.rotation == object.rotation && distance_squared(earlier) < resolve_state.static_same_position * resolve_state.static_same_position;
        };
        std::vector<StaticObject>& objects = resolve_state.static_objects[mesh_key];
        StaticObject* same = nullptr;
        // The same place as an object another draw already took this frame: still, but not that object.
        bool same_as_taken = false;
        StaticObject* nearest = nullptr;
        if (const auto previous = resolve_state.previous_static_objects.find(mesh_key); previous != resolve_state.previous_static_objects.end()) {
          auto& [earlier_key, earlier_objects] = *previous;
          // The draw order rarely changes: last frame's object at the same place in it is tried first.
          if (objects.size() < earlier_objects.size() && !earlier_objects[objects.size()].claimed && is_same(earlier_objects[objects.size()])) {
            same = &earlier_objects[objects.size()];
          } else {
            for (StaticObject& earlier : earlier_objects) {
              if (is_same(earlier)) {
                if (!earlier.claimed) {
                  same = &earlier;
                  break;
                }
                same_as_taken = true;
              } else if (!earlier.claimed && distance_squared(earlier) < MOVE_REACH * MOVE_REACH
                         && (nearest == nullptr || distance_squared(earlier) < distance_squared(*nearest))) {
                nearest = &earlier;
              }
            }
          }
        }
        if (same != nullptr) {
          same->claimed = true;
          object.id = same->id;
          object.moved_frame = same->moved_frame;
          object.routed_until_frame = same->routed_until_frame;
        } else if (same_as_taken) {
          object.id = resolve_state.next_static_object_id++;
        } else if (nearest != nullptr) {
          nearest->claimed = true;
          object.id = nearest->id;
          object.moved_frame = resolve_state.frame_index;
          object.routed_until_frame = (nearest->moved_frame + 1u == resolve_state.frame_index ? resolve_state.frame_index + ROUTED_FRAMES
                                                                                              : nearest->routed_until_frame);
#ifndef NDEBUG
          const double moved = std::sqrt(distance_squared(*nearest));
          ++resolve_state.static_moves;
          resolve_state.static_routes += (nearest->moved_frame + 1u == resolve_state.frame_index ? 1u : 0u);
          resolve_state.static_move_sum += moved;
          resolve_state.static_move_max = std::max(resolve_state.static_move_max, moved);
#endif
        } else {
          object.id = resolve_state.next_static_object_id++;
        }
        objects.push_back(object);
        if (!animates_vertices && object.routed_until_frame < resolve_state.frame_index) return CountSkip(Skip::NOT_MOVING, vertex_shader);
        moving_object = static_cast<std::uint64_t>(object.id) + 1u;
      }
    }
    if (uploaded) {
      // A CPU-built mesh's passes without depth writes keep their place in its draw order. One that writes neither color
      // nor depth leaves nothing in the image: the occlusion tests' boxes, rebuilt every frame, would each get a mask.
      ID3D11PixelShader* pixel_shader = nullptr;
      context->PSGetShader(&pixel_shader, nullptr, nullptr);
      bool writes_color = pixel_shader != nullptr;
      if (pixel_shader != nullptr) {
        pixel_shader->Release();
      }
      ID3D11BlendState* blend_state = nullptr;
      context->OMGetBlendState(&blend_state, nullptr, nullptr);
      if (writes_color && blend_state != nullptr) {
        D3D11_BLEND_DESC blend_desc = {};
        blend_state->GetDesc(&blend_desc);
        const std::size_t blended_targets = (blend_desc.IndependentBlendEnable ? std::size(blend_desc.RenderTarget) : 1u);
        writes_color = std::any_of(blend_desc.RenderTarget, blend_desc.RenderTarget + blended_targets,
                                   [](const D3D11_RENDER_TARGET_BLEND_DESC& target) { return target.RenderTargetWriteMask != 0u; });
      }
      if (blend_state != nullptr) {
        blend_state->Release();
      }
      draws_depth = writes_depth();
      if (!writes_color && !draws_depth) return CountSkip(Skip::NO_OUTPUT, vertex_shader);
    }
  }
  // A shader's bytecode can stand in for a geometry shader that only streams out its outputs: the clip position.
  constexpr UINT POSITION_STRIDE = sizeof(float) * 4u;
  constexpr D3D11_SO_DECLARATION_ENTRY POSITION_ENTRY = {.Stream = 0u, .SemanticName = "SV_Position", .SemanticIndex = 0u, .StartComponent = 0u, .ComponentCount = 4u, .OutputSlot = 0u};
  // A tessellated draw streams out its domain shader's positions instead, tessellated by a copy of its hull shader that
  // reads the factors the factor pass's domain shader handed on.
  const std::uint32_t hull_shader_hash = renodx::utils::state::GetCurrentShaderHash(cmd_list, reshade::api::pipeline_stage::hull_shader);
  const std::uint32_t domain_shader_hash = renodx::utils::state::GetCurrentShaderHash(cmd_list, reshade::api::pipeline_stage::domain_shader);
  const bool tessellated = hull_shader_hash != 0u;
  ID3D11HullShader* factor_hull_shader = nullptr;
  ID3D11DomainShader* factor_domain_shader = nullptr;
  ID3D11GeometryShader* domain_stream_out_shader = nullptr;
  // The bytecode is taken out under the lock and the shaders are created without it: creating a shader calls
  // OnInitPipeline, which takes the same lock.
  if (tessellated) {
    std::vector<std::uint8_t> hull_code;
    std::vector<std::uint8_t> domain_code;
    std::vector<std::uint8_t> factor_domain_code;
    {
      const std::unique_lock lock(motion_shaders.mutex);
      MotionHullShader& hull = motion_shaders.hull_shaders[hull_shader_hash];
      MotionDomainShader& domain = motion_shaders.domain_shaders[domain_shader_hash];
      hull_code = std::exchange(hull.code, {});
      domain_code = std::exchange(domain.code, {});
      factor_domain_code = std::exchange(domain.factor_code, {});
      factor_hull_shader = hull.factor_hull_shader;
      factor_domain_shader = domain.factor_domain_shader;
      domain_stream_out_shader = domain.stream_out_shader;
    }
    if (!hull_code.empty() || !domain_code.empty()) {
      ID3D11Device* device = nullptr;
      context->GetDevice(&device);
      if (!hull_code.empty()) {
        if (const HRESULT result = device->CreateHullShader(hull_code.data(), hull_code.size(), nullptr, &factor_hull_shader); FAILED(result)) {
          WarnOnce("cannot create a hull shader's copy that reads the patch factors; its tessellated draws keep the camera's motion", result);
        }
      }
      if (!domain_code.empty()) {
        if (const HRESULT result = device->CreateGeometryShaderWithStreamOutput(domain_code.data(), domain_code.size(), &POSITION_ENTRY, 1u, &POSITION_STRIDE, 1u,
                                                                                D3D11_SO_NO_RASTERIZED_STREAM, nullptr, &domain_stream_out_shader);
            FAILED(result)) {
          WarnOnce("a domain shader cannot stream out its positions; its tessellated draws keep the camera's motion", result);
        }
        if (!factor_domain_code.empty()) {
          if (const HRESULT result = device->CreateDomainShader(factor_domain_code.data(), factor_domain_code.size(), nullptr, &factor_domain_shader); FAILED(result)) {
            WarnOnce("cannot create the factor pass's domain shader for a domain shader; its tessellated draws keep the camera's motion", result);
          }
        }
      }
      device->Release();
      const std::unique_lock lock(motion_shaders.mutex);
      if (!hull_code.empty()) {
        motion_shaders.hull_shaders[hull_shader_hash].factor_hull_shader = factor_hull_shader;
      }
      if (!domain_code.empty()) {
        MotionDomainShader& domain = motion_shaders.domain_shaders[domain_shader_hash];
        domain.stream_out_shader = domain_stream_out_shader;
        domain.factor_domain_shader = factor_domain_shader;
      }
    }
  } else if (stream_out_pending) {
    std::vector<std::uint8_t> vertex_code;
    {
      const std::unique_lock lock(motion_shaders.mutex);
      MotionVertexShader& shader = motion_shaders.vertex_shaders[vertex_shader];
      vertex_code = std::exchange(shader.code, {});
      stream_out_shader = shader.stream_out_shader;
    }
    if (!vertex_code.empty()) {
      ID3D11Device* device = nullptr;
      context->GetDevice(&device);
      if (const HRESULT result = device->CreateGeometryShaderWithStreamOutput(vertex_code.data(), vertex_code.size(), &POSITION_ENTRY, 1u, &POSITION_STRIDE, 1u,
                                                                              D3D11_SO_NO_RASTERIZED_STREAM, nullptr, &stream_out_shader);
          FAILED(result)) {
        WarnOnce("a moving mesh's vertex shader cannot stream out its positions; its draws keep the camera's motion", result);
      }
      device->Release();
      const std::unique_lock lock(motion_shaders.mutex);
      motion_shaders.vertex_shaders[vertex_shader].stream_out_shader = stream_out_shader;
    }
  }
  const bool streams_tessellation = factor_hull_shader != nullptr && factor_domain_shader != nullptr && domain_stream_out_shader != nullptr;
  // Without its motion, a CPU-animated mesh keeps the camera motion of static geometry; a moved static mesh is masked.
  if (!skinned && moving_object == 0u && (tessellated ? !streams_tessellation : stream_out_shader == nullptr)) return CountSkip(Skip::NO_STREAM_OUT, vertex_shader);
  std::array<ID3D11RenderTargetView*, D3D11_SIMULTANEOUS_RENDER_TARGET_COUNT> saved_render_targets = {};
  ID3D11DepthStencilView* depth_view = nullptr;
  context->OMGetRenderTargets(static_cast<UINT>(saved_render_targets.size()), saved_render_targets.data(), &depth_view);
  auto release_render_targets = [&]() {
    for (ID3D11RenderTargetView* render_target : saved_render_targets) {
      if (render_target != nullptr) {
        render_target->Release();
      }
    }
    if (depth_view != nullptr) {
      depth_view->Release();
    }
  };
  if (depth_view == nullptr) {
    release_render_targets();
    return CountSkip(Skip::NO_DEPTH, vertex_shader);
  }
  ID3D11Resource* depth_resource = nullptr;
  depth_view->GetResource(&depth_resource);
  D3D11_TEXTURE2D_DESC depth_desc = {};
  static_cast<ID3D11Texture2D*>(depth_resource)->GetDesc(&depth_desc);
  depth_resource->Release();
  // Only the main view's depth: shadow maps, the velocity pass and other targets have other sizes.
  if (static_cast<float>(depth_desc.Width) != view_queue.render_width || static_cast<float>(depth_desc.Height) != view_queue.render_height
      || depth_desc.SampleDesc.Count != 1u) {
    release_render_targets();
    return CountSkip(Skip::OTHER_DEPTH, vertex_shader);
  }

  // The character targets follow the main depth: a resolution change without a new device recreates them.
  if (resolve_state.character_mask != nullptr) {
    D3D11_TEXTURE2D_DESC mask_desc = {};
    resolve_state.character_mask->GetDesc(&mask_desc);
    if (mask_desc.Width != depth_desc.Width || mask_desc.Height != depth_desc.Height) {
      ReleaseCharacterTargets();
    }
  }
  if (resolve_state.character_mask == nullptr) {
    ID3D11Device* device = nullptr;
    context->GetDevice(&device);
    D3D11_TEXTURE2D_DESC mask_desc = {
        .Width = depth_desc.Width,
        .Height = depth_desc.Height,
        .MipLevels = 1u,
        .ArraySize = 1u,
        .Format = DXGI_FORMAT_R8_UNORM,
        .SampleDesc = {.Count = 1u},
        .Usage = D3D11_USAGE_DEFAULT,
        .BindFlags = D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE,
    };
    D3D11_TEXTURE2D_DESC motion_desc = mask_desc;
    // Full precision: in NDC, half floats step by about half a pixel once the camera pans.
    motion_desc.Format = DXGI_FORMAT_R32G32_FLOAT;
    D3D11_TEXTURE2D_DESC character_depth_desc = mask_desc;
    character_depth_desc.Format = DXGI_FORMAT_R32_FLOAT;
    const D3D11_DEPTH_STENCIL_DESC depth_state_desc = {
        .DepthEnable = TRUE,
        .DepthWriteMask = D3D11_DEPTH_WRITE_MASK_ZERO,
        .DepthFunc = D3D11_COMPARISON_EQUAL,
    };
    const D3D11_TEXTURE2D_DESC factors_desc = {
        .Width = TESSELLATION_FACTOR_TARGET_WIDTH,
        .Height = TESSELLATION_FACTOR_TARGET_HEIGHT,
        .MipLevels = 1u,
        .ArraySize = 1u,
        .Format = DXGI_FORMAT_R32G32B32A32_FLOAT,
        .SampleDesc = {.Count = 1u},
        .Usage = D3D11_USAGE_DEFAULT,
        .BindFlags = D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE,
    };
    const std::array<D3D11_INPUT_ELEMENT_DESC, 2> motion_input_elements = {{
        {.SemanticName = "CURRENT", .Format = DXGI_FORMAT_R32G32B32A32_FLOAT, .InputSlot = 0u, .InputSlotClass = D3D11_INPUT_PER_VERTEX_DATA},
        {.SemanticName = "PREVIOUS", .Format = DXGI_FORMAT_R32G32B32A32_FLOAT, .InputSlot = 1u, .InputSlotClass = D3D11_INPUT_PER_VERTEX_DATA},
    }};
    // WarnOnce keeps the message text, so each creation names its failure with a literal.
    auto created = [](HRESULT result, std::string_view message) {
      if (FAILED(result)) {
        WarnOnce(message, result);
      }
      return SUCCEEDED(result);
    };
    const bool targets_created = created(device->CreateTexture2D(&mask_desc, nullptr, &resolve_state.character_mask), "cannot create the character mask")
                                 && created(device->CreateRenderTargetView(resolve_state.character_mask, nullptr, &resolve_state.character_mask_rtv), "cannot create the character mask's render target view")
                                 && created(device->CreateShaderResourceView(resolve_state.character_mask, nullptr, &resolve_state.character_mask_srv), "cannot create the character mask's shader resource view")
                                 && created(device->CreatePixelShader(__upscaling_character_mask.data(), __upscaling_character_mask.size(), nullptr, &resolve_state.character_mask_shader), "cannot create the character mask shader")
                                 && created(device->CreatePixelShader(__upscaling_batched_mask.data(), __upscaling_batched_mask.size(), nullptr, &resolve_state.batched_mask_shader), "cannot create the batched mask shader")
                                 && created(device->CreateDepthStencilState(&depth_state_desc, &resolve_state.character_mask_depth_state), "cannot create the character mask's depth state")
                                 && created(device->CreateTexture2D(&motion_desc, nullptr, &resolve_state.character_motion), "cannot create the character motion target")
                                 && created(device->CreateRenderTargetView(resolve_state.character_motion, nullptr, &resolve_state.character_motion_rtv), "cannot create the character motion's render target view")
                                 && created(device->CreateShaderResourceView(resolve_state.character_motion, nullptr, &resolve_state.character_motion_srv), "cannot create the character motion's shader resource view")
                                 && created(device->CreateTexture2D(&character_depth_desc, nullptr, &resolve_state.character_depth), "cannot create the character depth target")
                                 && created(device->CreateRenderTargetView(resolve_state.character_depth, nullptr, &resolve_state.character_depth_rtv), "cannot create the character depth's render target view")
                                 && created(device->CreateShaderResourceView(resolve_state.character_depth, nullptr, &resolve_state.character_depth_srv), "cannot create the character depth's shader resource view")
                                 && created(device->CreateVertexShader(__upscaling_motion_vertex.data(), __upscaling_motion_vertex.size(), nullptr, &resolve_state.motion_vertex_shader), "cannot create the motion vertex shader")
                                 && created(device->CreatePixelShader(__upscaling_motion_pixel.data(), __upscaling_motion_pixel.size(), nullptr, &resolve_state.motion_pixel_shader), "cannot create the motion pixel shader")
                                 && created(device->CreateInputLayout(motion_input_elements.data(), static_cast<UINT>(motion_input_elements.size()),
                                                                      __upscaling_motion_vertex.data(), __upscaling_motion_vertex.size(), &resolve_state.motion_input_layout), "cannot create the motion input layout")
                                 && created(device->CreateTexture2D(&factors_desc, nullptr, &resolve_state.tessellation_factors), "cannot create the tessellation factor target")
                                 && created(device->CreateRenderTargetView(resolve_state.tessellation_factors, nullptr, &resolve_state.tessellation_factors_rtv), "cannot create the tessellation factors' render target view")
                                 && created(device->CreateShaderResourceView(resolve_state.tessellation_factors, nullptr, &resolve_state.tessellation_factors_srv), "cannot create the tessellation factors' shader resource view")
                                 && created(device->CreateGeometryShader(__upscaling_factor_geometry.data(), __upscaling_factor_geometry.size(), nullptr, &resolve_state.factor_geometry_shader), "cannot create the factor geometry shader")
                                 && created(device->CreatePixelShader(__upscaling_factor_pixel.data(), __upscaling_factor_pixel.size(), nullptr, &resolve_state.factor_pixel_shader), "cannot create the factor pixel shader");
    device->Release();
    if (!targets_created) {
      ReleaseCharacterTargets();
      TurnOffAntiAliasing("cannot create the character targets");
      release_render_targets();
      return false;
    }
    constexpr std::array<float, 4> CLEAR_COLOR = {0.f, 0.f, 0.f, 0.f};
    context->ClearRenderTargetView(resolve_state.character_mask_rtv, CLEAR_COLOR.data());
    context->ClearRenderTargetView(resolve_state.character_depth_rtv, CLEAR_COLOR.data());
    constexpr std::array<float, 4> MOTION_CLEAR_COLOR = {CHARACTER_MOTION_UNKNOWN, CHARACTER_MOTION_UNKNOWN, 0.f, 0.f};
    context->ClearRenderTargetView(resolve_state.character_motion_rtv, MOTION_CLEAR_COLOR.data());
  }

  issue_draw();

  // Stream-out writes triangles as a list: a list or patch list keeps its count, a strip of n indices yields n - 2; a
  // nine or twelve point patch adds its neighbors' corners, triangles that lie on the same mesh.
  D3D11_PRIMITIVE_TOPOLOGY topology = D3D11_PRIMITIVE_TOPOLOGY_UNDEFINED;
  context->IAGetPrimitiveTopology(&topology);
  const int control_points = static_cast<int>(topology) - static_cast<int>(D3D11_PRIMITIVE_TOPOLOGY_1_CONTROL_POINT_PATCHLIST) + 1;
  const bool triangle_patches = topology >= D3D11_PRIMITIVE_TOPOLOGY_3_CONTROL_POINT_PATCHLIST && topology <= D3D11_PRIMITIVE_TOPOLOGY_32_CONTROL_POINT_PATCHLIST
                                && control_points % 3 == 0;
  UINT streamed_vertices = 0u;
  if (topology == D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST || triangle_patches) {
    streamed_vertices = draw_range[0];
  } else if (topology == D3D11_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP && draw_range[0] > 2u) {
    streamed_vertices = (draw_range[0] - 2u) * 3u;
  }
  ID3D11HullShader* hull_shader = nullptr;
  context->HSGetShader(&hull_shader, nullptr, nullptr);
  ID3D11DomainShader* domain_shader = nullptr;
  context->DSGetShader(&domain_shader, nullptr, nullptr);

  // Without motion it takes the mask, except a static mesh moved only by its transform: it keeps the camera's motion, which
  // held until it began to move.
  const bool takes_mask = moving_object == 0u || animates_vertices;
  // Its motion or mask joined the batch drawn at the end of the frame.
  bool batched = false;
  // Gives back what the draw holds before it returns without its mask.
  auto release_draw_state = [&]() {
    for (IUnknown* saved : std::initializer_list<IUnknown*>{hull_shader, domain_shader}) {
      if (saved != nullptr) {
        saved->Release();
      }
    }
    release_render_targets();
  };
  // Each patch of a tessellated draw takes a texel of the factor target.
  const UINT patches = (triangle_patches ? draw_range[0] / static_cast<UINT>(control_points) : 0u);
  const bool captures = (tessellated ? streams_tessellation && patches <= TESSELLATION_FACTOR_TARGET_WIDTH * TESSELLATION_FACTOR_TARGET_HEIGHT
                                     : stream_out_shader != nullptr)
                        && draw_range[1] == 1u && streamed_vertices != 0u;
  // Tested with equal depth, a pass without depth writes would mark only where it happens to match (a decal's outline);
  // one that streams out still takes its place in the draw order below.
  if (!draws_depth && !captures) {
    release_draw_state();
    CountSkip(Skip::NO_DEPTH_WRITES, vertex_shader);
    // The game's draw was issued above.
    return true;
  }
  if (captures) {
    const auto [index_buffer, index_offset] = bound_index_buffer();
    // FNV-1a over what identifies the draw's mesh, not its vertex buffers, which cloth alternates between frames, its
    // scene object (none for CPU cloth and debris) and its hull and domain shaders, which last frame's constants must fit;
    // the occurrence counter then separates the rest drawn more than once.
    // A rewritten mesh whose indices were uploaded within the window took its index buffer from a pool that changes
    // between frames, and may reuse one unchanged (chains); a stable index buffer still tells identical CPU cloth and
    // debris apart.
    const BufferUploads index_uploads = uploads_of(index_buffer);
    const bool pooled_index_buffer = !skinned && index_uploads.last != UINT64_MAX && resolve_state.frame_index - index_uploads.last <= REWRITE_WINDOW;
    const std::uint64_t mesh_index_buffer = (pooled_index_buffer ? 0u : index_buffer);
    std::uint64_t draw_key = 14695981039346656037ull;
    auto mix = [&](std::uint64_t value) {
      draw_key = (draw_key ^ value) * 1099511628211ull;
    };
    for (std::uint64_t value : {static_cast<std::uint64_t>(vertex_shader), static_cast<std::uint64_t>(indexed), mesh_index_buffer, index_offset,
                                static_cast<std::uint64_t>(draw_range[0]), static_cast<std::uint64_t>(draw_range[2]), static_cast<std::uint64_t>(draw_range[3]),
                                reinterpret_cast<std::uint64_t>(drawing_scene_info), (drawing_scene_info != nullptr ? 0u : moving_object),
                                static_cast<std::uint64_t>(hull_shader_hash), static_cast<std::uint64_t>(domain_shader_hash)}) {
      mix(value);
    }
    mix(resolve_state.draw_occurrences[draw_key]++);
    if (!draws_depth) {
      release_draw_state();
      CountSkip(Skip::NO_DEPTH_WRITES, vertex_shader);
      return true;
    }

    ID3D11Device* device = nullptr;
    context->GetDevice(&device);
    std::array<ID3D11Buffer*, VERTEX_CONSTANT_SLOTS> current_constants = {};
    context->VSGetConstantBuffers(0u, VERTEX_CONSTANT_SLOTS, current_constants.data());
    // A tessellated draw's hull and domain shader constants, replayed with last frame's.
    std::array<ID3D11Buffer*, VERTEX_CONSTANT_SLOTS> current_hull_constants = {};
    std::array<ID3D11Buffer*, VERTEX_CONSTANT_SLOTS> current_domain_constants = {};
    if (tessellated) {
      context->HSGetConstantBuffers(0u, VERTEX_CONSTANT_SLOTS, current_hull_constants.data());
      context->DSGetConstantBuffers(0u, VERTEX_CONSTANT_SLOTS, current_domain_constants.data());
    }
    std::array<ID3D11Buffer*, CAPTURED_VERTEX_BUFFER_SLOTS> current_vertex_buffers = {};
    std::array<UINT, CAPTURED_VERTEX_BUFFER_SLOTS> vertex_strides = {};
    std::array<UINT, CAPTURED_VERTEX_BUFFER_SLOTS> vertex_offsets = {};
    context->IAGetVertexBuffers(0u, CAPTURED_VERTEX_BUFFER_SLOTS, current_vertex_buffers.data(), vertex_strides.data(), vertex_offsets.data());
    CapturedConstants& captured = resolve_state.captured_constants[draw_key];
    const std::uint32_t previous_set = captured.latest;
    const std::uint32_t current_set = 1u - captured.latest;
    // A draw keeps its data from its second frame in a row and gets motion from its third: draws seen only once, such as
    // those reading a ring buffer at new offsets every frame, keep nothing. One with a lasting identity (an engine scene
    // object, a static mesh's id) keeps it from its first frame.
    const bool seen_last_frame = captured.frame != UINT64_MAX && captured.frame + 1u == resolve_state.frame_index;
    const bool keeps_data = seen_last_frame || drawing_scene_info != nullptr || (moving_object != 0u && moving_object != ANIMATED_IN_ORDER);
    const UINT required_bytes = streamed_vertices * static_cast<UINT>(sizeof(float) * 4u);
    bool has_previous = false;

    // The view buffer once per frame (the vertex shader's b1, or a tessellated draw's domain shader b5, whose
    // view-projection rows are the same): the motion takes each frame's jitter out with it.
    const std::uint32_t view_slot = static_cast<std::uint32_t>(resolve_state.frame_index & 1u);
    ID3D11Buffer* view_source = (tessellated ? current_domain_constants[5] : current_constants[1]);
    if (resolve_state.view_copy_frames[view_slot] != resolve_state.frame_index && view_source != nullptr) {
      D3D11_BUFFER_DESC view_desc = {};
      view_source->GetDesc(&view_desc);
      ID3D11Buffer*& view_copy = resolve_state.view_copies[view_slot];
      if (view_copy != nullptr) {
        D3D11_BUFFER_DESC copy_desc = {};
        view_copy->GetDesc(&copy_desc);
        if (copy_desc.ByteWidth != view_desc.ByteWidth) {
          view_copy->Release();
          view_copy = nullptr;
        }
      }
      if (view_copy == nullptr) {
        const D3D11_BUFFER_DESC copy_desc = {.ByteWidth = view_desc.ByteWidth, .Usage = D3D11_USAGE_DEFAULT, .BindFlags = D3D11_BIND_CONSTANT_BUFFER};
        if (const HRESULT result = device->CreateBuffer(&copy_desc, nullptr, &view_copy); FAILED(result)) {
          WarnOnce("cannot create the view buffer copy; moving draws keep the camera's motion until two frames in a row get a copy", result);
        }
      }
      if (view_copy != nullptr) {
        context->CopyResource(view_copy, view_source);
        resolve_state.view_copy_frames[view_slot] = resolve_state.frame_index;
      }
    }
    const bool views_kept = resolve_state.view_copy_frames[view_slot] == resolve_state.frame_index
                            && resolve_state.view_copy_frames[1u - view_slot] + 1u == resolve_state.frame_index;

    // Dynamic vertex buffers and those the CPU uploaded this frame hold this frame's shape: a tessellated draw's previous
    // pass reads last frame's copy.
    std::array<ID3D11Buffer*, CAPTURED_VERTEX_BUFFER_SLOTS> previous_vertex_buffers = current_vertex_buffers;
    std::array<UINT, CAPTURED_VERTEX_BUFFER_SLOTS> previous_vertex_offsets = vertex_offsets;
    std::array<UINT, CAPTURED_VERTEX_BUFFER_SLOTS> previous_vertex_strides = vertex_strides;
    if (tessellated) {
      has_previous = captured.copied_frame != UINT64_MAX && captured.copied_frame + 1u == resolve_state.frame_index && views_kept;
      bool copied = true;
      // Copies a game buffer into same-sized copy (recreated when the size changed); a null source clears the copy.
      auto copy_buffer = [&](ID3D11Buffer* source, UINT bind_flags, ID3D11Buffer** copy) {
        if (!keeps_data) return;
        if (source == nullptr) {
          if (*copy != nullptr) {
            (*copy)->Release();
          }
          *copy = nullptr;
          return;
        }
        D3D11_BUFFER_DESC game_desc = {};
        source->GetDesc(&game_desc);
        if (*copy != nullptr) {
          D3D11_BUFFER_DESC copy_desc = {};
          (*copy)->GetDesc(&copy_desc);
          if (copy_desc.ByteWidth != game_desc.ByteWidth) {
            (*copy)->Release();
            *copy = nullptr;
          }
        }
        if (*copy == nullptr) {
          const D3D11_BUFFER_DESC copy_desc = {.ByteWidth = game_desc.ByteWidth, .Usage = D3D11_USAGE_DEFAULT, .BindFlags = bind_flags};
          if (const HRESULT result = device->CreateBuffer(&copy_desc, nullptr, copy); FAILED(result)) {
            WarnOnce("cannot copy a tessellated mesh's constants or vertices; it keeps the camera's motion next frame", result);
            copied = false;
            return;
          }
        }
        context->CopyResource(*copy, source);
      };
      for (UINT slot = 0u; slot < VERTEX_CONSTANT_SLOTS; ++slot) {
        copy_buffer(current_constants[slot], D3D11_BIND_CONSTANT_BUFFER, &captured.buffers[current_set][slot]);
        copy_buffer(current_hull_constants[slot], D3D11_BIND_CONSTANT_BUFFER, &captured.hull_buffers[current_set][slot]);
        copy_buffer(current_domain_constants[slot], D3D11_BIND_CONSTANT_BUFFER, &captured.domain_buffers[current_set][slot]);
      }
      for (UINT slot = 0u; slot < CAPTURED_VERTEX_BUFFER_SLOTS; ++slot) {
        ID3D11Buffer* dynamic_buffer = nullptr;
        if (current_vertex_buffers[slot] != nullptr) {
          D3D11_BUFFER_DESC desc = {};
          current_vertex_buffers[slot]->GetDesc(&desc);
          if (desc.Usage == D3D11_USAGE_DYNAMIC || uploads_of(reinterpret_cast<std::uint64_t>(current_vertex_buffers[slot])).last == resolve_state.frame_index) {
            dynamic_buffer = current_vertex_buffers[slot];
          }
        }
        copy_buffer(dynamic_buffer, D3D11_BIND_VERTEX_BUFFER, &captured.vertex_buffers[current_set][slot]);
        captured.vertex_offsets[current_set][slot] = vertex_offsets[slot];
        captured.vertex_strides[current_set][slot] = vertex_strides[slot];
        if (captured.vertex_buffers[previous_set][slot] != nullptr) {
          previous_vertex_buffers[slot] = captured.vertex_buffers[previous_set][slot];
          previous_vertex_offsets[slot] = captured.vertex_offsets[previous_set][slot];
          previous_vertex_strides[slot] = captured.vertex_strides[previous_set][slot];
        } else if (dynamic_buffer != nullptr) {
          // Written this frame without last frame's copy: the replay would pair last frame's constants with this frame's
          // shape.
          has_previous = false;
        }
      }
      if (keeps_data) {
        captured.latest = current_set;
        captured.copied_frame = (copied ? resolve_state.frame_index : UINT64_MAX);
      }
    } else {
      ID3D11Buffer* previous_positions = captured.positions[captured.latest_positions];
      D3D11_BUFFER_DESC positions_desc = {};
      if (previous_positions != nullptr) {
        previous_positions->GetDesc(&positions_desc);
      }
      const bool positions_kept = previous_positions != nullptr && captured.positions_frame + 1u == resolve_state.frame_index;
      const bool same_vertex_count = positions_desc.ByteWidth == required_bytes;
      has_previous = positions_kept && same_vertex_count && views_kept;
#ifndef NDEBUG
      if (cpu_built) {
        ++resolve_state.cpu_built_captures;
        resolve_state.cpu_built_with_history += (has_previous ? 1u : 0u);
      }
#endif
      if (!positions_kept) {
        CountSkip(Skip::HISTORY_NOT_LAST_FRAME, vertex_shader);
      } else if (!same_vertex_count) {
        CountSkip(Skip::HISTORY_VERTEX_COUNT, vertex_shader);
      } else if (!views_kept) {
        CountSkip(Skip::HISTORY_NO_VIEW_COPY, vertex_shader);
      }
    }
    captured.frame = resolve_state.frame_index;

    D3D11_VIEWPORT viewport = {};
    UINT viewport_count = 1u;
    context->RSGetViewports(&viewport_count, &viewport);
    D3D11_RASTERIZER_DESC motion_rasterizer_desc = {.FillMode = D3D11_FILL_SOLID, .CullMode = D3D11_CULL_BACK, .DepthClipEnable = TRUE};
    ID3D11RasterizerState* game_rasterizer_state = nullptr;
    context->RSGetState(&game_rasterizer_state);
    if (game_rasterizer_state != nullptr) {
      game_rasterizer_state->GetDesc(&motion_rasterizer_desc);
      game_rasterizer_state->Release();
    }
    motion_rasterizer_desc.CullMode = D3D11_CULL_NONE;
    motion_rasterizer_desc.ScissorEnable = FALSE;
    // A tessellated draw's positions: sized from its patches at first, then grown when an earlier frame's stream-out
    // statistics show they did not fit (that frame's triangles past the end keep the camera's motion).
    if (tessellated) {
      constexpr UINT TRIANGLE_BYTES = sizeof(float) * 4u * 3u;
      constexpr UINT FIRST_TRIANGLES_PER_PATCH = 64u;
      constexpr UINT MIN_POSITION_BYTES = 64u << 10u;
      UINT wanted_bytes = std::max({captured.tessellated_bytes, patches * FIRST_TRIANGLES_PER_PATCH * TRIANGLE_BYTES, MIN_POSITION_BYTES});
      if (captured.statistics_pending) {
        D3D11_QUERY_DATA_SO_STATISTICS statistics = {};
        // S_FALSE: not done yet.
        const HRESULT statistics_result = context->GetData(captured.tessellated_statistics, &statistics, sizeof(statistics), D3D11_ASYNC_GETDATA_DONOTFLUSH);
        if (statistics_result == S_OK) {
          captured.statistics_pending = false;
#ifndef NDEBUG
          if (captured.tessellated_bytes != 0u) {
            const double fill = static_cast<double>(statistics.PrimitivesStorageNeeded * TRIANGLE_BYTES) / captured.tessellated_bytes;
            resolve_state.tessellated_fill_min = (resolve_state.tessellated_measures == 0u ? fill : std::min(resolve_state.tessellated_fill_min, fill));
            resolve_state.tessellated_fill_max = std::max(resolve_state.tessellated_fill_max, fill);
            ++resolve_state.tessellated_measures;
          }
#endif
          if (statistics.PrimitivesStorageNeeded > statistics.NumPrimitivesWritten) {
            // Twice that, for a mesh that tessellates finer as it comes closer.
            wanted_bytes = std::max(wanted_bytes, static_cast<UINT>(std::min<UINT64>(statistics.PrimitivesStorageNeeded * TRIANGLE_BYTES * 2u, UINT_MAX / 2u)));
          }
        } else if (FAILED(statistics_result)) {
          WarnOnce("cannot read a stream-out statistics query; a tessellated mesh's positions keep their size", statistics_result);
          captured.tessellated_statistics->Release();
          captured.tessellated_statistics = nullptr;
          captured.statistics_pending = false;
          captured.measures_positions = false;
        }
      }
      if (wanted_bytes != captured.tessellated_bytes) {
        // The new pair replaces the old one only once both exist: on failure the old one keeps the triangles that fit
        // and the size stops growing.
        std::array<ID3D11Buffer*, 2> resized_positions = {};
        const D3D11_BUFFER_DESC positions_desc = {.ByteWidth = wanted_bytes, .Usage = D3D11_USAGE_DEFAULT, .BindFlags = D3D11_BIND_STREAM_OUTPUT | D3D11_BIND_VERTEX_BUFFER};
        HRESULT positions_result = device->CreateBuffer(&positions_desc, nullptr, &resized_positions[0]);
        if (SUCCEEDED(positions_result)) {
          positions_result = device->CreateBuffer(&positions_desc, nullptr, &resized_positions[1]);
        }
        const bool resized = SUCCEEDED(positions_result);
        const std::array<ID3D11Buffer*, 2>& unused_positions = (resized ? captured.tessellated_positions : resized_positions);
        for (ID3D11Buffer* positions : unused_positions) {
          if (positions != nullptr) {
            positions->Release();
          }
        }
        if (resized) {
          captured.tessellated_positions = resized_positions;
          captured.tessellated_bytes = wanted_bytes;
        } else {
          WarnOnce("cannot create a tessellated mesh's position buffers; it keeps their size, or the camera's motion without any", positions_result);
          captured.measures_positions = false;
          // Without an earlier pair, the failed size stays so that it is not tried again.
          if (captured.tessellated_positions[0] == nullptr) {
            captured.tessellated_bytes = wanted_bytes;
          }
        }
      }
      if (captured.tessellated_statistics == nullptr && captured.measures_positions) {
        const D3D11_QUERY_DESC statistics_desc = {.Query = D3D11_QUERY_SO_STATISTICS};
        if (const HRESULT result = device->CreateQuery(&statistics_desc, &captured.tessellated_statistics); FAILED(result)) {
          WarnOnce("cannot create a stream-out statistics query; a tessellated mesh's positions keep their size", result);
          captured.measures_positions = false;
        }
      }
    }
    // A draw keeping its data streams this frame's positions into the buffer that does not hold last frame's.
    ID3D11Buffer** current_positions = &captured.positions[1u - captured.latest_positions];
    if (!tessellated && keeps_data) {
      D3D11_BUFFER_DESC positions_desc = {};
      if (*current_positions != nullptr) {
        (*current_positions)->GetDesc(&positions_desc);
      }
      if (*current_positions != nullptr && positions_desc.ByteWidth != required_bytes) {
        (*current_positions)->Release();
        *current_positions = nullptr;
      }
      if (*current_positions == nullptr) {
        const D3D11_BUFFER_DESC kept_desc = {
            .ByteWidth = required_bytes, .Usage = D3D11_USAGE_DEFAULT, .BindFlags = D3D11_BIND_STREAM_OUTPUT | D3D11_BIND_VERTEX_BUFFER};
        if (const HRESULT result = device->CreateBuffer(&kept_desc, nullptr, current_positions); FAILED(result)) {
          WarnOnce("cannot create a moving object's position buffer; it keeps the camera's motion", result);
        }
      }
    }
    // A draw keeping nothing that takes the mask streams this frame's positions into a buffer of the frame's pool, so its
    // mask joins the batch.
    bool pooled = false;
    if (!tessellated && !keeps_data && takes_mask) {
      // The smallest free buffer that fits, else the next free one remade larger: a large mesh's buffer follows it through
      // the draw order.
      constexpr UINT MIN_POOL_BYTES = 16u << 10u;
      std::vector<ID3D11Buffer*>& pool = resolve_state.mask_positions;
      const std::size_t taken = resolve_state.mask_positions_used;
      std::size_t fitting = pool.size();
      UINT fitting_bytes = UINT_MAX;
      for (std::size_t slot = taken; slot < pool.size(); ++slot) {
        if (pool[slot] == nullptr) continue;
        D3D11_BUFFER_DESC positions_desc = {};
        pool[slot]->GetDesc(&positions_desc);
        if (positions_desc.ByteWidth >= required_bytes && positions_desc.ByteWidth < fitting_bytes) {
          fitting = slot;
          fitting_bytes = positions_desc.ByteWidth;
          // No buffer is smaller than the pool's minimum.
          if (fitting_bytes == std::max(required_bytes, MIN_POOL_BYTES)) break;
        }
      }
      if (fitting == pool.size()) {
        if (taken == pool.size()) {
          pool.push_back(nullptr);
        }
        fitting = taken;
        if (pool[taken] != nullptr) {
          pool[taken]->Release();
          pool[taken] = nullptr;
        }
        const D3D11_BUFFER_DESC pool_desc = {
            .ByteWidth = std::max(required_bytes, MIN_POOL_BYTES), .Usage = D3D11_USAGE_DEFAULT, .BindFlags = D3D11_BIND_STREAM_OUTPUT | D3D11_BIND_VERTEX_BUFFER};
        if (const HRESULT result = device->CreateBuffer(&pool_desc, nullptr, &pool[taken]); FAILED(result)) {
          WarnOnce("cannot create a position buffer for a moving mesh's mask; on its first frame its mask is drawn at the draw", result);
        }
      }
      std::swap(pool[taken], pool[fitting]);
      if (pool[taken] != nullptr) {
        current_positions = &pool[taken];
        pooled = true;
        ++resolve_state.mask_positions_used;
      }
    }

    const bool streams = (tessellated ? captured.tessellated_positions[0] != nullptr && captured.tessellated_positions[1] != nullptr
                                      : (keeps_data || pooled) && *current_positions != nullptr);
    if (streams) {
      ID3D11GeometryShader* saved_geometry_shader = nullptr;
      context->GSGetShader(&saved_geometry_shader, nullptr, nullptr);
      std::array<ID3D11Buffer*, D3D11_SO_BUFFER_SLOT_COUNT> saved_stream_out = {};
      context->SOGetTargets(D3D11_SO_BUFFER_SLOT_COUNT, saved_stream_out.data());
      constexpr UINT STREAM_OUT_OFFSET = 0u;
      if (tessellated) {
        std::array<D3D11_VIEWPORT, D3D11_VIEWPORT_AND_SCISSORRECT_OBJECT_COUNT_PER_PIPELINE> saved_viewports = {};
        UINT saved_viewport_count = static_cast<UINT>(saved_viewports.size());
        context->RSGetViewports(&saved_viewport_count, saved_viewports.data());
        ID3D11RasterizerState* saved_rasterizer_state = nullptr;
        context->RSGetState(&saved_rasterizer_state);
        ID3D11BlendState* saved_blend_state = nullptr;
        std::array<float, 4> saved_blend_factor = {};
        UINT saved_sample_mask = 0u;
        context->OMGetBlendState(&saved_blend_state, saved_blend_factor.data(), &saved_sample_mask);
        ID3D11PixelShader* saved_pixel_shader = nullptr;
        context->PSGetShader(&saved_pixel_shader, nullptr, nullptr);
        ID3D11ShaderResourceView* saved_factor_slot = nullptr;
        context->HSGetShaderResources(TESSELLATION_FACTOR_SLOT, 1u, &saved_factor_slot);

        // The factor pass: the game's hull shader with this frame's inputs, each patch's factors written into its texel of
        // the factor target, cleared so that the patches the hull shader culls stay culled.
        constexpr std::array<float, 4> CULLED = {0.f, 0.f, 0.f, 0.f};
        context->ClearRenderTargetView(resolve_state.tessellation_factors_rtv, CULLED.data());
        context->OMSetRenderTargets(1u, &resolve_state.tessellation_factors_rtv, nullptr);
        constexpr D3D11_VIEWPORT FACTORS_VIEWPORT = {.Width = TESSELLATION_FACTOR_TARGET_WIDTH, .Height = TESSELLATION_FACTOR_TARGET_HEIGHT, .MaxDepth = 1.f};
        context->RSSetViewports(1u, &FACTORS_VIEWPORT);
        context->RSSetState(nullptr);
        context->OMSetBlendState(nullptr, nullptr, 0xFFFFFFFFu);
        context->DSSetShader(factor_domain_shader, nullptr, 0u);
        context->GSSetShader(resolve_state.factor_geometry_shader, nullptr, 0u);
        context->PSSetShader(resolve_state.factor_pixel_shader, nullptr, 0u);
        issue_draw();

        // Both frames' clip positions from the game's domain shader, tessellated alike by the hull shader's copy with
        // these factors: last frame's with last frame's constants and vertices.
        context->OMSetRenderTargets(0u, nullptr, nullptr);
        context->HSSetShaderResources(TESSELLATION_FACTOR_SLOT, 1u, &resolve_state.tessellation_factors_srv);
        context->HSSetShader(factor_hull_shader, nullptr, 0u);
        context->DSSetShader(domain_shader, nullptr, 0u);
        context->GSSetShader(domain_stream_out_shader, nullptr, 0u);
        if (has_previous) {
          context->VSSetConstantBuffers(0u, VERTEX_CONSTANT_SLOTS, captured.buffers[previous_set].data());
          context->HSSetConstantBuffers(0u, VERTEX_CONSTANT_SLOTS, captured.hull_buffers[previous_set].data());
          context->DSSetConstantBuffers(0u, VERTEX_CONSTANT_SLOTS, captured.domain_buffers[previous_set].data());
          context->IASetVertexBuffers(0u, CAPTURED_VERTEX_BUFFER_SLOTS, previous_vertex_buffers.data(), previous_vertex_strides.data(), previous_vertex_offsets.data());
          context->SOSetTargets(1u, &captured.tessellated_positions[1], &STREAM_OUT_OFFSET);
          issue_draw();
          context->IASetVertexBuffers(0u, CAPTURED_VERTEX_BUFFER_SLOTS, current_vertex_buffers.data(), vertex_strides.data(), vertex_offsets.data());
          context->VSSetConstantBuffers(0u, VERTEX_CONSTANT_SLOTS, current_constants.data());
          context->HSSetConstantBuffers(0u, VERTEX_CONSTANT_SLOTS, current_hull_constants.data());
          context->DSSetConstantBuffers(0u, VERTEX_CONSTANT_SLOTS, current_domain_constants.data());
        }
        context->SOSetTargets(1u, &captured.tessellated_positions[0], &STREAM_OUT_OFFSET);
        const bool measures = captured.measures_positions && captured.tessellated_statistics != nullptr && !captured.statistics_pending;
        if (measures) {
          context->Begin(captured.tessellated_statistics);
        }
        issue_draw();
        if (measures) {
          context->End(captured.tessellated_statistics);
          captured.statistics_pending = true;
        }

        context->HSSetShaderResources(TESSELLATION_FACTOR_SLOT, 1u, &saved_factor_slot);
        context->HSSetShader(hull_shader, nullptr, 0u);
        context->OMSetRenderTargets(static_cast<UINT>(saved_render_targets.size()), saved_render_targets.data(), depth_view);
        context->RSSetViewports(saved_viewport_count, saved_viewports.data());
        context->RSSetState(saved_rasterizer_state);
        context->OMSetBlendState(saved_blend_state, saved_blend_factor.data(), saved_sample_mask);
        context->PSSetShader(saved_pixel_shader, nullptr, 0u);
        for (IUnknown* saved : std::initializer_list<IUnknown*>{saved_rasterizer_state, saved_blend_state, saved_pixel_shader, saved_factor_slot}) {
          if (saved != nullptr) {
            saved->Release();
          }
        }
      } else {
        context->GSSetShader(stream_out_shader, nullptr, 0u);
        context->SOSetTargets(1u, current_positions, &STREAM_OUT_OFFSET);
        issue_draw();
      }
      // An offset of -1 appends where each restored target left off.
      constexpr std::array<UINT, D3D11_SO_BUFFER_SLOT_COUNT> APPEND_OFFSETS = {UINT_MAX, UINT_MAX, UINT_MAX, UINT_MAX};
      context->SOSetTargets(D3D11_SO_BUFFER_SLOT_COUNT, saved_stream_out.data(), APPEND_OFFSETS.data());
      context->GSSetShader(saved_geometry_shader, nullptr, 0u);
      context->DSSetShader(domain_shader, nullptr, 0u);
      for (IUnknown* saved : std::initializer_list<IUnknown*>{saved_geometry_shader, saved_stream_out[0], saved_stream_out[1], saved_stream_out[2], saved_stream_out[3]}) {
        if (saved != nullptr) {
          saved->Release();
        }
      }
      if (!tessellated && keeps_data) {
        // This frame's positions become next frame's previous ones.
        captured.latest_positions = 1u - captured.latest_positions;
        captured.positions_frame = resolve_state.frame_index;
      }
      // A draw without last frame's positions marks its mask and depth without motion, batched with the motion so that
      // later draws in front hide it as they hide motion.
      batched = has_previous || takes_mask;
      if (batched) {
        // The batch's view pair, from its first draw with motion: masks need none.
        if (has_previous && resolve_state.batch_view == nullptr) {
          resolve_state.batch_view = resolve_state.view_copies[view_slot];
          resolve_state.batch_previous_view = resolve_state.view_copies[1u - view_slot];
          for (IUnknown* object : std::initializer_list<IUnknown*>{resolve_state.batch_view, resolve_state.batch_previous_view}) {
            if (object != nullptr) {
              object->AddRef();
            }
          }
        }
        auto batch = std::find_if(resolve_state.motion_batches.begin(), resolve_state.motion_batches.end(), [&](const MotionBatch& candidate) {
          return candidate.depth_view == depth_view && std::memcmp(&candidate.viewport, &viewport, sizeof(viewport)) == 0
                 && std::memcmp(&candidate.rasterizer_desc, &motion_rasterizer_desc, sizeof(motion_rasterizer_desc)) == 0;
        });
        if (batch == resolve_state.motion_batches.end()) {
          MotionBatch& added = resolve_state.motion_batches.emplace_back(
              MotionBatch{.depth_view = depth_view, .viewport = viewport, .rasterizer_desc = motion_rasterizer_desc});
          depth_view->AddRef();
          if (const HRESULT result = device->CreateRasterizerState(&motion_rasterizer_desc, &added.rasterizer_state); FAILED(result)) {
            WarnOnce("cannot create a motion batch's rasterizer state; its motion is drawn with the default rasterizer state (back-face culling, no depth bias)", result);
          }
          batch = std::prev(resolve_state.motion_batches.end());
        }
        ID3D11Buffer* current_buffer = (tessellated ? captured.tessellated_positions[0] : *current_positions);
        ID3D11Buffer* previous_buffer = nullptr;
        if (has_previous) {
          previous_buffer = (tessellated ? captured.tessellated_positions[1] : captured.positions[1u - captured.latest_positions]);
        }
        const MotionObject& object = batch->objects.emplace_back(MotionObject{.current = current_buffer, .previous = previous_buffer});
        object.current->AddRef();
        if (object.previous != nullptr) {
          object.previous->AddRef();
          ++resolve_state.motion_draws;
        } else {
          ++resolve_state.motion_fallbacks;
        }
      }
    }
    device->Release();
    for (const std::array<ID3D11Buffer*, VERTEX_CONSTANT_SLOTS>& buffers : {current_constants, current_hull_constants, current_domain_constants}) {
      for (ID3D11Buffer* buffer : buffers) {
        if (buffer != nullptr) {
          buffer->Release();
        }
      }
    }
    for (ID3D11Buffer* buffer : current_vertex_buffers) {
      if (buffer != nullptr) {
        buffer->Release();
      }
    }
  }

  // Batched draws are done; a mesh the stream-out path cannot take is masked at the draw, except a tessellated one, which
  // keeps the camera's motion: walls the game draws later would not hide its mask.
  if (batched || tessellated || (captures && !takes_mask)) {
    release_draw_state();
    return true;
  }
  ID3D11DepthStencilState* saved_depth_state = nullptr;
  UINT saved_stencil_ref = 0u;
  context->OMGetDepthStencilState(&saved_depth_state, &saved_stencil_ref);
  ID3D11BlendState* saved_blend_state = nullptr;
  std::array<float, 4> saved_blend_factor = {};
  UINT saved_sample_mask = 0u;
  context->OMGetBlendState(&saved_blend_state, saved_blend_factor.data(), &saved_sample_mask);
  ID3D11PixelShader* saved_pixel_shader = nullptr;
  context->PSGetShader(&saved_pixel_shader, nullptr, nullptr);
  const std::array<ID3D11RenderTargetView*, 3> character_targets = {resolve_state.character_mask_rtv, resolve_state.character_motion_rtv, resolve_state.character_depth_rtv};
  context->OMSetRenderTargets(static_cast<UINT>(character_targets.size()), character_targets.data(), depth_view);
  context->OMSetDepthStencilState(resolve_state.character_mask_depth_state, 0u);
  context->OMSetBlendState(nullptr, nullptr, 0xFFFFFFFFu);
  context->PSSetShader(resolve_state.character_mask_shader, nullptr, 0u);
  issue_draw();
  ++resolve_state.motion_fallbacks;

  context->OMSetRenderTargets(static_cast<UINT>(saved_render_targets.size()), saved_render_targets.data(), depth_view);
  context->OMSetDepthStencilState(saved_depth_state, saved_stencil_ref);
  context->OMSetBlendState(saved_blend_state, saved_blend_factor.data(), saved_sample_mask);
  context->PSSetShader(saved_pixel_shader, nullptr, 0u);
  for (IUnknown* saved : std::initializer_list<IUnknown*>{saved_depth_state, saved_blend_state, saved_pixel_shader}) {
    if (saved != nullptr) {
      saved->Release();
    }
  }
  release_draw_state();
  return true;
}

}  // namespace batmanac::upscaling
