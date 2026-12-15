// Multiplies the filtered occlusion of the selected ambient occlusion technique into the scene color, raised to the
// Strength setting. The blend multiplies color by source color and keeps alpha.

#include "../shared.h"

Texture2D<float> filtered_occlusion : register(t0);

float4 main(float4 position : SV_Position) : SV_Target {
  const float occlusion = filtered_occlusion.Load(int3(position.xy, 0));
  // Handle strength 0 separately, because pow(0, 0) is not 1. For any other strength, pow(0, strength) is 0.
  const float darkening = (CUSTOM_AMBIENT_OCCLUSION_STRENGTH == 0.f ? 1.f : pow(occlusion, CUSTOM_AMBIENT_OCCLUSION_STRENGTH));
  return float4(darkening.xxx, 1.f);
}
