// The upscaler's output with the accumulated scene alpha (1 - device depth, read by the later passes), into a texture copied
// back over the scene.

#include "./upscaling_common.hlsli"

Texture2D<float4> upscaler_output_texture : register(t1);
Texture2D<float> accumulated_alpha_texture : register(t2);
RWTexture2D<float4> composite_output : register(u0);

[numthreads(8, 8, 1)]
void main(uint3 dispatch_thread_id: SV_DispatchThreadID) {
  uint width, height;
  scene_texture.GetDimensions(width, height);
  if (dispatch_thread_id.x >= width || dispatch_thread_id.y >= height) return;

  const int2 pixel = int2(dispatch_thread_id.xy);
  composite_output[pixel] = float4(max(0.f, upscaler_output_texture.Load(int3(pixel, 0)).rgb), accumulated_alpha_texture.Load(int3(pixel, 0)));
}
