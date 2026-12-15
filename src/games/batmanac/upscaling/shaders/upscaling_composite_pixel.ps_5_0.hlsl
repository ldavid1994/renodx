// The upscaler output with the accumulated scene alpha (1 - device depth, read by the later passes), drawn over the
// scene. The second target, bound only while held-back particles wait for their replay, keeps a copy for soft
// particles, which read the scene they draw into. When the depth priority group 1 scene was copied before groups 2-3
// overwrote its alpha, that copy takes the group 1 alpha.

Texture2D<float4> upscaler_output_texture : register(t0);
Texture2D<float> accumulated_alpha_texture : register(t1);
Texture2D<float4> group_one_scene_texture : register(t2);

cbuffer snapshot_alpha : register(b0) {
  float use_group_one_alpha;
};

void main(float4 position: SV_Position, out float4 scene: SV_Target0, out float4 particle_snapshot: SV_Target1) {
  const int3 pixel = int3(position.xy, 0);
  scene = float4(max(0.f, upscaler_output_texture.Load(pixel).rgb), accumulated_alpha_texture.Load(pixel));
  particle_snapshot = float4(scene.rgb, (use_group_one_alpha != 0.f ? group_one_scene_texture.Load(pixel).a : scene.a));
}
