// Marks a moving draw without last frame's positions in the end-of-frame batch: the character mask, its motion unknown,
// and its device depth, which the batch's equal test against the final depth makes this pixel's surface.

#include "../../shared.h"

float4 main(float4 position: SV_Position, out float2 motion: SV_Target1, out float device_depth: SV_Target2) : SV_Target0 {
  motion = CHARACTER_MOTION_UNKNOWN;
  device_depth = position.z;
  return 1.f;
}
