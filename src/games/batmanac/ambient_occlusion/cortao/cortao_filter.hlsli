// CORTAO's depth- and normal-aware filter of the occlusion. CORTAO_LARGE_FILTER is 0 for 5 taps or 1 for 13.

// CORTAOFilterPass.h's tap loops redeclare the outer loop's variable.
#pragma warning(disable : 3078)

#define CORTAO_HLSL            1
#define CORTAO_FILTER_SYMMETRY 1
#include "./CORTAOFilterPass.h"

cbuffer FilterConstants : register(b0) {
  CORTAOFilterPassParameters parameters;
}

Texture2D<float> packed_data : register(t0);
Texture2D<float> occlusion : register(t1);
SamplerState nearest_border_sampler : register(s0);
RWTexture2D<unorm float> filtered_output : register(u0);

cortao_uint4 cortao_gatherPackedData(cortao_float2 texture_coords, cortao_int2 offset) {
  return asuint(packed_data.Gather(nearest_border_sampler, texture_coords, offset));
}

cortao_half4 cortao_gatherSSAO(cortao_float2 texture_coords, cortao_int2 offset) {
  return occlusion.Gather(nearest_border_sampler, texture_coords, offset);
}

void cortao_writeFilterOutput(cortao_int2 pixel, cortao_half filtered) {
  filtered_output[pixel] = filtered;
}

// Each thread filters one 2x2 quad.
[numthreads(8, 8, 1)]
void main(uint2 quad : SV_DispatchThreadID) {
  cortao_filterPass(quad, parameters);
}
