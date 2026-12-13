// The per-frame constants of the upscaler's input pass and of the motion blur passes after the upscale.

#include "../../shared.h"

cbuffer upscaling_constants : register(b0) {
  // A camera-relative point of the current view to the previous frame's clip space, row vectors.
  row_major float4x4 view_to_previous_clip;
  // 1/P[0][0], 1/P[1][1], 1 - P[2][2], 1/P[3][2] of the unjittered projection.
  float4 projection_terms;
  // 1 when the character mask exists.
  float character_mask_valid;
  // Where the jitter moved this frame's image, in pixels (x right, y down).
  float2 jitter_pixels;
  // 1 when the depth history holds the previous resolved frame.
  float depth_history_valid;
  // jitter_pixels of the previous resolved frame.
  float2 previous_jitter_pixels;
  // Frames in one cycle of the jitter sequence.
  float jitter_phase_count;
  // 1 when this frame's projection got a jitter sample: only those frames count toward the depth history's average.
  float jitter_sampled;
  // 1 when FSR evaluates the frame: its reactive and transparency & composition masks replace DLSS's bias mask.
  float fsr_masks;
  // 1 when the glass depth (t8) holds this frame's museum glass.
  float glass_depth_valid;
  // The motion blur's tile size in pixels, its longest blur half-vector.
  float motion_blur_tile_size;
  // A 30 fps frame's duration over this frame's: scales one frame's motion to a 30 fps frame's.
  float motion_blur_fps_scale;
};

// The camera's motion in pixels of a still point on the unjittered ray of uv at the given device depth. The view point is
// homogeneous, (x, y, 1, 1 / view distance): distant surfaces keep their precision, and the sky becomes a point at
// infinity. A point behind the previous camera has no previous position on screen: no motion, not reprojected.
float2 CameraMotion(float2 unjittered_uv, float device_depth, float infinite_depth, float2 screen_size, out bool reprojected) {
  const float2 ndc = float2(unjittered_uv.x * 2.f - 1.f, 1.f - unjittered_uv.y * 2.f);
  const float4 view_point = float4(ndc * projection_terms.xy, 1.f, (device_depth - infinite_depth) * projection_terms.w);
  const float4 previous_clip = mul(view_point, view_to_previous_clip);
  const float2 previous_uv = float2(previous_clip.x, -previous_clip.y) / previous_clip.w * 0.5f + 0.5f;
  const float2 motion = (previous_uv - unjittered_uv) * screen_size;
  reprojected = previous_clip.w > 0.f && all(isfinite(motion));
  return (reprojected ? motion : 0.f);
}
