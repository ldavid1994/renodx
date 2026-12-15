// CORTAO's prepass. Packs each pixel's linear depth and its normal from depth into one float, and builds the mips.

// CORTAOPrepass.h's normal mask compares a signed shift with an unsigned value.
#pragma warning(disable : 3203)

#define CORTAO_HLSL                   1
#define CORTAO_PERSPECTIVE_PROJECTION 1
#include "./CORTAOPrepass.h"
#include "./cortao_depth_normal.hlsli"

cbuffer PrepassConstants : register(b0) {
  CORTAOPrepassParameters parameters;
  float4 unproject_params;
}

Texture2D<float> depth_buffer : register(t0);
// Use R32_FLOAT views. cs_5_0 has no typed R32_UINT texture reads, so the packed bits pass through asfloat and asuint.
RWTexture2D<float> packed_data_mips[8] : register(u0);

cortao_float cortao_loadDepth(cortao_int2 pixel) {
  return depth_buffer.Load(int3(pixel, 0));
}

cortao_float3 cortao_loadNormal(cortao_int2 pixel) {
  return CortaoDepthNormal(depth_buffer, pixel, cortao_getResolution(parameters.packedResolution), parameters.depthScale, parameters.depthOffset, unproject_params);
}

void cortao_writePackedData(cortao_int2 pixel, cortao_int mip, cortao_uint data) {
  packed_data_mips[mip][pixel] = asfloat(data);
}

[numthreads(8, 8, 1)]
void main(uint2 pixel : SV_DispatchThreadID) {
  cortao_prepass(pixel, parameters);
}
