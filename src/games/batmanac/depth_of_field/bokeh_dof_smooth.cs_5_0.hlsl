// Bokeh depth of field, last pass. A 3x3 tent filter over both layers evens out the gathers' sample pattern.

#include "./bokeh_dof.hlsli"

// Blur radii between which the filter widens from nothing to its full size.
#define SMOOTH_START_RADIUS 2.f
#define SMOOTH_FULL_RADIUS 6.f

Texture2D<float4> scene_texture : register(t0);
Texture2D<float4> far_texture : register(t1);
Texture2D<float4> tile_radii : register(t2);
Texture2D<float4> near_texture : register(t3);
// The prefiltered layers, which already hold zeros in the tiles without blur on that side.
RWTexture2D<float4> smooth_far : register(u0);
RWTexture2D<float4> smooth_near : register(u1);
SamplerState clamp_sampler : register(s0);

// The tonemap uber pass's constant buffers.
cbuffer cb0 : register(b0) {
  float4 cb0[10];
}
cbuffer cb2 : register(b2) {
  float4 cb2[2];
}

// Four bilinear samples, half a texel from the center at full width, add up to the tent.
float4 SampleTent(Texture2D<float4> layer, float2 center, float2 texel_size, float width) {
  const float2 offset = texel_size * (0.5f * width);
  return 0.25f * (layer.SampleLevel(clamp_sampler, center + offset * float2(-1.f, -1.f), 0.f) + layer.SampleLevel(clamp_sampler, center + offset * float2(1.f, -1.f), 0.f)
                  + layer.SampleLevel(clamp_sampler, center + offset * float2(-1.f, 1.f), 0.f) + layer.SampleLevel(clamp_sampler, center + offset * float2(1.f, 1.f), 0.f));
}

// Widens with the pixel's own blur, so light blurs keep their detail.
float TentWidth(float radius) {
  return saturate((radius - SMOOTH_START_RADIUS) / (SMOOTH_FULL_RADIUS - SMOOTH_START_RADIUS));
}

[numthreads(8, 8, 1)]
void main(uint3 group: SV_GroupID, uint3 id: SV_DispatchThreadID) {
  const float4 radii = tile_radii[group.xy];
  [branch]
  if (max(-radii.x, radii.y) > BOKEH_SHARP_RADIUS) {
    uint2 scene_size, half_size;
    scene_texture.GetDimensions(scene_size.x, scene_size.y);
    smooth_far.GetDimensions(half_size.x, half_size.y);
    const float2 own_radii = LargestBlur(scene_texture, clamp_sampler, id.xy, cb2[1], cb0[8], cb0[9]) * BokehMaxRadius(scene_size.y);
    const float2 texel_size = 1.f / half_size;
    const float2 center = (id.xy + 0.5f) * texel_size;
    [branch]
    if (radii.y > BOKEH_SHARP_RADIUS) {
      smooth_far[id.xy] = SampleTent(far_texture, center, texel_size, TentWidth(own_radii.x));
    }
    [branch]
    if (-radii.x > BOKEH_SHARP_RADIUS) {
      // Where the near layer spreads over other surfaces, the pixel has no near blur of its own. It then takes the full
      // width, which fades to the own blur's width as that blur appears.
      smooth_near[id.xy] = SampleTent(near_texture, center, texel_size, max(TentWidth(own_radii.y), 1.f - BokehBlend(own_radii.y)));
    }
  }
}
