// Marks the pixels of a moving draw in the character mask at the draw, with its motion unknown and its device depth, so
// that an earlier character's data underneath is not reused and the check before the upscaler clears the mask where a
// later draw hid it. The add-on moves the SV_Position input to the register the game's vertex shader writes it to.

#include "../../shared.h"

float4 main(float4 position: SV_Position, out float2 motion: SV_Target1, out float device_depth: SV_Target2) : SV_Target0 {
  motion = CHARACTER_MOTION_UNKNOWN;
  device_depth = position.z;
  return 1.f;
}
