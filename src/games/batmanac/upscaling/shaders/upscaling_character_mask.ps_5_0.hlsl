// Marks the pixels of a moving draw in the character mask right after the draw, with unknown motion and its device
// depth. This prevents data of an earlier character underneath from being reused, and lets the check before the
// upscaler clear the mask where a later draw hid it.
// The add-on moves the SV_Position input to the register that the game's vertex shader writes.

#include "../../shared.h"

float4 main(float4 position: SV_Position, out float2 motion: SV_Target1, out float device_depth: SV_Target2) : SV_Target0 {
  motion = CHARACTER_MOTION_UNKNOWN;
  device_depth = position.z;
  return 1.f;
}
