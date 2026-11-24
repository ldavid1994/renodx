// The upscaler's output with the accumulated scene alpha (1 - device depth, read by the later passes), drawn over the
// scene. The second target, bound only while held-back particles wait for their replay, keeps a copy for soft particles,
// which read the scene they draw into.

Texture2D<float4> upscaler_output_texture : register(t0);
Texture2D<float> accumulated_alpha_texture : register(t1);

void main(float4 position: SV_Position, out float4 scene: SV_Target0, out float4 particle_snapshot: SV_Target1) {
  const int3 pixel = int3(position.xy, 0);
  scene = float4(max(0.f, upscaler_output_texture.Load(pixel).rgb), accumulated_alpha_texture.Load(pixel));
  particle_snapshot = scene;
}
