// GT-VBAO's first pass: builds XeGTAO's view-depth pyramid (5 mips) from the scene depth.

#include "./gtvbao_common.hlsli"

Texture2D<float> depth_buffer : register(t0);
SamplerState point_clamp_sampler : register(s0);
// Use lpfloat, because FXC matches the typedef that XeGTAO_PrefilterDepths16x16 declares and not its underlying type.
RWTexture2D<lpfloat> view_depth_mip0 : register(u0);
RWTexture2D<lpfloat> view_depth_mip1 : register(u1);
RWTexture2D<lpfloat> view_depth_mip2 : register(u2);
RWTexture2D<lpfloat> view_depth_mip3 : register(u3);
RWTexture2D<lpfloat> view_depth_mip4 : register(u4);

// Each thread writes a 2x2 block of mip 0, so a group covers 16x16 pixels.
[numthreads(8, 8, 1)]
void main(uint2 thread : SV_DispatchThreadID, uint2 group_thread : SV_GroupThreadID) {
  XeGTAO_PrefilterDepths16x16(thread, group_thread, consts, depth_buffer, point_clamp_sampler, view_depth_mip0, view_depth_mip1, view_depth_mip2,
                              view_depth_mip3, view_depth_mip4);
}
