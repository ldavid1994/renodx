// Marks a moving draw without last-frame positions in the end-of-frame batch. Writes the character mask, unknown motion
// and its device depth. The batch's EQUAL test against the final depth limits this to pixels where the draw is the
// visible surface.

#include "../../shared.h"

float4 main(float4 position: SV_Position, out float2 motion: SV_Target1, out float device_depth: SV_Target2) : SV_Target0 {
  motion = CHARACTER_MOTION_UNKNOWN;
  device_depth = position.z;
  return 1.f;
}
