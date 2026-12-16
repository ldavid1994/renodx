/*
 * Copyright (C) 2026 boostedwarr
 * SPDX-License-Identifier: MIT
 */

#pragma once

namespace batmanac::upscaling {

// How the engine built and moved the mesh of a draw, known before any D3D11 state is read.
struct MeshDrawTraits {
  bool skinned_factory = false;
  // Whether the draw uses a sprite, beam, trail or lens flare vertex factory.
  bool particle_sprites = false;
  bool mesh_particle = false;
  bool instanced_emitter = false;
  bool tessellated = false;
  // Whether the vertex shader reads the mesh's LocalToWorld from its object constants.
  bool reads_object_transform = false;
  bool shader_animated = false;
  bool apex_chunks = false;
  // Whether the engine updated or re-attached the primitive since the last player render.
  bool moved = false;
  // Whether a mesh that is not skinned takes vertices or indices that the CPU wrote since the last player render. Always
  // true for sprites and instanced emitters.
  bool cpu_built = false;
  // Whether a player-view draw call of a rope proxy is running on this thread.
  bool in_rope_draw_call = false;
};

// Whether a mesh looks exactly as it did in the last player render, so that the camera's motion is right for it.
// Mesh particles and rope draw calls return false even when they hold still, because their draws are also recorded.
[[nodiscard]] constexpr bool StaysInPlace(const MeshDrawTraits& traits) {
  if (traits.skinned_factory || traits.mesh_particle || traits.cpu_built || traits.in_rope_draw_call || traits.shader_animated) return false;
  return !traits.reads_object_transform || (!traits.apex_chunks && !traits.moved);
}

}  // namespace batmanac::upscaling
