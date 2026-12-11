// The upscaler's input pass: the scene and the per-frame constants.

#include "../shared.h"

// rgb: jittered scene color, a: 1 - device depth (the CPU projection's z), where the scene stores depth.
Texture2D<float4> scene_texture : register(t0);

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
};
