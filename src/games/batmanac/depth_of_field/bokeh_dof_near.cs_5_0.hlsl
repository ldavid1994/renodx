// Bokeh depth of field, near gather.
// The output holds the near layer's color multiplied by its opacity, with the opacity in alpha.

#define GATHER_NEAR 1
#include "./bokeh_dof_gather.hlsli"

[numthreads(8, 8, 1)]
void main(uint3 group: SV_GroupID, uint3 id: SV_DispatchThreadID) {
  float4 result = 0.f;
  const float4 radii = tile_radii[group.xy];
  [branch]
  if (-radii.x > BOKEH_SHARP_RADIUS) {
    uint2 scene_size;
    scene_texture.GetDimensions(scene_size.x, scene_size.y);
    const float4 near_surface = GatherSurfaces(id.xy, BokehMaxRadius(scene_size.y), -radii.x, radii.z, 0.f, false).same;
    if (near_surface.a > 0.f) {
      result = float4(near_surface.rgb / near_surface.a, 1.f) * Opacity(near_surface.a);
    }
  }
  output[id.xy] = result;
}
