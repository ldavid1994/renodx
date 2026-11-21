// The upscaler's output drawn over the scene, with the accumulated scene alpha (1 - device depth, read by the later passes).

Texture2D<float4> upscaler_output_texture : register(t0);
Texture2D<float> accumulated_alpha_texture : register(t1);

float4 main(float4 position: SV_Position) : SV_Target {
  const int3 pixel = int3(position.xy, 0);
  return float4(max(0.f, upscaler_output_texture.Load(pixel).rgb), accumulated_alpha_texture.Load(pixel));
}
