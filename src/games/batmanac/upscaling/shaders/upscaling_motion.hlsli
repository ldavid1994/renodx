// Shared by the motion shaders: each frame's view-projection and jitter, and the vertex passed from the motion vertex
// shader to the motion pixel shader.

// View-projection rows (row vectors) of the current frame, then of the previous frame.
cbuffer current_view : register(b1) {
  float4 view_projection_rows[4];
};

cbuffer previous_view : register(b11) {
  float4 previous_view_projection_rows[4];
};

// NDC offset that the jitter added to each frame's image.
cbuffer view_jitters : register(b12) {
  float2 current_jitter_ndc;
  float2 previous_jitter_ndc;
};

struct MotionVertex {
  float4 position : SV_Position;
  float4 current_clip : TEXCOORD0;
  float4 previous_clip : TEXCOORD1;
};

// Rasterize at the current position. Remove each frame's jitter from its position.
MotionVertex MakeMotionVertex(float4 current_clip, float4 previous_clip) {
  MotionVertex output;
  output.position = current_clip;
  output.current_clip = current_clip;
  output.current_clip.xy -= current_jitter_ndc * current_clip.w;
  output.previous_clip = previous_clip;
  output.previous_clip.xy -= previous_jitter_ndc * previous_clip.w;
  return output;
}
