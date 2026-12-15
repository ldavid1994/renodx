// GT-VBAO denoise: the XeGTAO edge-aware blur of the occlusion term, GTVBAO_LAST_PASS 1 for the last pass (full
// strength, the term scaled back to visibility), 0 for the passes before it.

#include "./gtvbao_common.hlsli"

// lpfloat: FXC matches the typedef XeGTAO_Denoise declares, not its type. The occlusion term, written as R8_UINT, is read
// through an R8_UNORM view.
Texture2D<lpfloat> occlusion_term : register(t0);
Texture2D<lpfloat> edges : register(t1);
SamplerState point_clamp_sampler : register(s0);
RWTexture2D<uint> denoised_output : register(u0);

// Each thread denoises two pixels side by side.
[numthreads(XE_GTAO_NUMTHREADS_X, XE_GTAO_NUMTHREADS_Y, 1)]
void main(uint2 thread : SV_DispatchThreadID) {
  XeGTAO_Denoise(thread * uint2(2u, 1u), consts, occlusion_term, edges, point_clamp_sampler, denoised_output, GTVBAO_LAST_PASS != 0);
}
