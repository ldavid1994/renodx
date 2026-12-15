// Clears masks and motion that were written right after their draws, where a later draw hid them. It is drawn over the
// whole screen at the device depth that each pixel's motion was written with, with a GREATER depth test against the
// final depth.
// A surface that writes no depth (the Ocean) keeps its motion where it is nearer than the final depth.

#include "../../shared.h"

Texture2D<float> character_depth_texture : register(t0);

float4 main(float4 position: SV_Position, out float2 motion: SV_Target1, out float depth: SV_Depth) : SV_Target0 {
  depth = character_depth_texture.Load(int3(position.xy, 0));
  motion = CHARACTER_MOTION_UNKNOWN;
  return 0.f;
}
