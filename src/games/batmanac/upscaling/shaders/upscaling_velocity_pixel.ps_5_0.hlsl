// Marks a tessellated draw in the character mask and writes its motion (previous minus current NDC) and device depth.
// Uses the clip positions that its velocity copies computed for this frame and last frame, each without its frame's
// jitter.

#include "../../shared.h"
#include "./upscaling_motion.hlsli"

float4 main(float4 position: SV_Position, float4 current_clip: TEXCOORD0, float4 previous_clip: TEXCOORD1,
            out float2 motion: SV_Target1, out float device_depth: SV_Target2) : SV_Target0 {
  const float2 current_ndc = current_clip.xy / current_clip.w - current_jitter_ndc;
  const float2 previous_ndc = previous_clip.xy / previous_clip.w - previous_jitter_ndc;
  // A point behind the previous camera had no position on screen.
  motion = (previous_clip.w > 0.f ? previous_ndc - current_ndc : CHARACTER_MOTION_UNKNOWN);
  device_depth = position.z;
  return 1.f;
}
