// Shared by the motion shaders: the view-projection and jitter of each frame, and the vertex the motion vertex shader
// hands the motion pixel shader.

// The view-projection rows (row vectors) of the current frame, then of the previous frame.
cbuffer current_view : register(b1) {
  float4 view_projection_rows[4];
};

cbuffer previous_view : register(b11) {
  float4 previous_view_projection_rows[4];
};

// The NDC offset the jitter added to the image of each frame.
cbuffer view_jitters : register(b12) {
  float2 current_jitter_ndc;
  float2 previous_jitter_ndc;
};

struct MotionVertex {
  float4 position : SV_Position;
  float4 current_clip : TEXCOORD0;
  float4 previous_clip : TEXCOORD1;
};

// Rasterized at the current position; both positions lose the jitter of their frame.
MotionVertex MakeMotionVertex(float4 current_clip, float4 previous_clip) {
  MotionVertex output;
  output.position = current_clip;
  output.current_clip = current_clip;
  output.current_clip.xy -= current_jitter_ndc * current_clip.w;
  output.previous_clip = previous_clip;
  output.previous_clip.xy -= previous_jitter_ndc * previous_clip.w;
  return output;
}
