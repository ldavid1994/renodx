// CORTAO's main pass with CORTAO_SAMPLE_COUNT samples and its 16-ray lookup table. Writes the occlusion of each pixel.

#define CORTAO_HLSL                   1
#define CORTAO_PERSPECTIVE_PROJECTION 1
#define CORTAO_RAY_COUNT              16
#define CORTAO_OCCLUDER_LOOKUP_TABLE  1
#include "./CORTAOMainPass.h"
#include "./cortao_depth_normal.hlsli"

cbuffer MainConstants : register(b0) {
  CORTAOMainPassParameters parameters;
  // The prepass's depthScale and depthOffset, used for the normal from depth.
  float2 depth_terms;
}

Texture2D<float> packed_data : register(t0);
Texture2D<float> depth_buffer : register(t1);
Texture3D<float> occluder_lookup_table : register(t2);
SamplerState nearest_border_sampler : register(s0);
SamplerState nearest_clamp_sampler : register(s1);
RWTexture2D<unorm float> occlusion_output : register(u0);

cortao_uint cortao_samplePackedData(cortao_float2 texture_coords, cortao_float mip) {
  return asuint(packed_data.SampleLevel(nearest_border_sampler, texture_coords, mip));
}

cortao_half3 cortao_loadNormal(cortao_int2 pixel) {
  return CortaoDepthNormal(depth_buffer, pixel, cortao_getResolution(parameters.packedResolution), depth_terms.x, depth_terms.y, parameters.unprojectParams);
}

// The table's R16_UNORM texels store the ray bits.
cortao_uint cortao_sampleOccluderLookupTable(cortao_float3 texture_coords) {
  return uint(occluder_lookup_table.SampleLevel(nearest_clamp_sampler, texture_coords, 0.f) * 65535.f + 0.5f);
}

void cortao_writeResult(cortao_int2 pixel, cortao_half occlusion, cortao_half3 bent_normal, cortao_half3x3 tangent_space_transform, cortao_uint ray_bits) {
  occlusion_output[pixel] = occlusion;
}

// A group's 256 threads cover its 16x16 pixels in Morton order.
uint2 MortonPixel(uint index) {
  uint2 pixel = uint2(index, index >> 1u) & 0x5555u;
  pixel = (pixel ^ (pixel >> 1u)) & 0x3333u;
  pixel = (pixel ^ (pixel >> 2u)) & 0x0F0Fu;
  return (pixel ^ (pixel >> 4u)) & 0x00FFu;
}

[numthreads(16, 16, 1)]
void main(uint2 group : SV_GroupID, uint index : SV_GroupIndex) {
  cortao_mainPass(group * 16u + MortonPixel(index), parameters);
}
