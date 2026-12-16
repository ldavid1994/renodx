// Bokeh depth of field, prefilter of one layer: the half-resolution pixels on one side of the focus plane, with mips.
// PREFILTER_NEAR selects the side.

#include "./bokeh_dof.hlsli"

Texture2D<float4> scene_texture : register(t0);
Texture2D<float4> tile_radii : register(t1);
// Color multiplied by the blur, with the blur as a share of the maximum radius in alpha. Sharp pixels and pixels of the
// other layer then add nothing, at any mip and under any filtering.
RWTexture2D<float4> layer_mips[BOKEH_MIP_COUNT] : register(u0);
// The squared blur. Divided by alpha, it gives the true blur of a texel that the layer covers only partly.
RWTexture2D<float> squared_blur_mips[BOKEH_MIP_COUNT] : register(u4);

// The tonemap uber pass's constant buffers.
cbuffer cb0 : register(b0) {
  float4 cb0[10];
}
cbuffer cb2 : register(b2) {
  float4 cb2[2];
}

struct Texel {
  float4 color;
  float squared_blur;
};

// One tile at half resolution. Each mip is written over the top-left texels of the one before.
groupshared Texel texels[8][8];

void WriteTexel(uint mip, uint2 position, Texel texel) {
  layer_mips[mip][position] = texel.color;
  squared_blur_mips[mip][position] = texel.squared_blur;
}

[numthreads(8, 8, 1)]
void main(uint3 group: SV_GroupID, uint3 thread: SV_GroupThreadID, uint3 id: SV_DispatchThreadID) {
  Texel texel = (Texel)0;
  const float4 radii = tile_radii[group.xy];
  // Tiles out of the blur's reach store zeros, which neighboring tiles may sample.
  [branch]
  if ((PREFILTER_NEAR ? -radii.x : radii.y) > BOKEH_SHARP_RADIUS) {
    uint2 scene_size;
    scene_texture.GetDimensions(scene_size.x, scene_size.y);
    const float max_radius = BokehMaxRadius(scene_size.y);
    [unroll]
    for (uint i = 0; i < 4; ++i) {
      const float4 scene = scene_texture[min(id.xy * 2 + uint2(i & 1, i >> 1), scene_size - 1)];
      if (!IsUnusableColor(scene.rgb)) {
        const float signed_blur = SignedBlur(scene.a, cb2[1], cb0[8], cb0[9]);
        const float blur = PREFILTER_NEAR ? -signed_blur : signed_blur;
        // Fade in pixels that just left focus, so they do not pop.
        const float weight = BokehBlend(blur * max_radius) * max(blur, 0.f) * 0.25f;
        texel.color += float4(scene.rgb, 1.f) * weight;
        texel.squared_blur += blur * weight;
      }
    }
  }
  WriteTexel(0, id.xy, texel);
  texels[thread.y][thread.x] = texel;

  [unroll]
  for (uint mip = 1; mip < BOKEH_MIP_COUNT; ++mip) {
    GroupMemoryBarrierWithGroupSync();
    const uint mip_size = 8u >> mip;
    const bool writes = all(thread.xy < mip_size);
    if (writes) {
      texel = (Texel)0;
      [unroll]
      for (uint i = 0; i < 4; ++i) {
        const Texel source = texels[thread.y * 2 + (i >> 1)][thread.x * 2 + (i & 1)];
        texel.color += source.color * 0.25f;
        texel.squared_blur += source.squared_blur * 0.25f;
      }
      WriteTexel(mip, group.xy * mip_size + thread.xy, texel);
    }
    // Every read of the last mip ends before the first write of this one.
    GroupMemoryBarrierWithGroupSync();
    if (writes) {
      texels[thread.y][thread.x] = texel;
    }
  }
}
