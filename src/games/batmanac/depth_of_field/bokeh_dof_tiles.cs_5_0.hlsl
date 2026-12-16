// Bokeh depth of field, tile pass: the range of the near and far blur radii in each 16x16 tile.

#include "./bokeh_dof.hlsli"

Texture2D<float4> scene_texture : register(t0);
SamplerState clamp_sampler : register(s0);
// The most negative (near) and most positive (far) radius, then the smallest near and far radius of the blurred pixels.
RWTexture2D<float4> tile_radii : register(u0);
RWBuffer<uint> dispatch_arguments : register(u1);

// The tonemap uber pass's constant buffers.
cbuffer cb0 : register(b0) {
  float4 cb0[10];
}
cbuffer cb2 : register(b2) {
  float4 cb2[2];
}

[numthreads(8, 8, 1)]
void main(uint3 id: SV_DispatchThreadID) {
  uint2 scene_size;
  scene_texture.GetDimensions(scene_size.x, scene_size.y);
  const uint2 tile_count = (scene_size + BOKEH_TILE_SIZE - 1) / BOKEH_TILE_SIZE;
  if (any(id.xy >= tile_count)) return;

  const float max_radius = BokehMaxRadius(scene_size.y);
  float4 radii = float4(0.f, 0.f, BOKEH_NO_RADIUS, BOKEH_NO_RADIUS);
  // Each gather reads the 2x2 pixels around their shared corner. Past the border, it repeats the last ones.
  [loop]
  for (uint y = 1; y < BOKEH_TILE_SIZE; y += 2) {
    [loop]
    for (uint x = 1; x < BOKEH_TILE_SIZE; x += 2) {
      const float4 depths = scene_texture.GatherAlpha(clamp_sampler, float2(id.xy * BOKEH_TILE_SIZE + uint2(x, y)) / scene_size);
      [unroll]
      for (uint i = 0; i < 4; ++i) {
        const float radius = SignedBlur(depths[i], cb2[1], cb0[8], cb0[9]) * max_radius;
        radii.xy = float2(min(radii.x, radius), max(radii.y, radius));
        radii.zw = float2(-radius > BOKEH_SHARP_RADIUS ? min(radii.z, -radius) : radii.z, radius > BOKEH_SHARP_RADIUS ? min(radii.w, radius) : radii.w);
      }
    }
  }

  tile_radii[id.xy] = radii;
  // One blurred tile is enough to dispatch the half-resolution passes.
  if (max(-radii.x, radii.y) > BOKEH_SHARP_RADIUS) {
    InterlockedMax(dispatch_arguments[0], tile_count.x);
  }
}
