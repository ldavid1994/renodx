// Particle fire flipbook (Flaming_Torch_RGB, Low_Flames) 0x31BEE4DD: flipbook texture times the particle color. Outside
// Vanilla the texture clipped red is rebuilt before the particle color.

#include "../common.hlsli"

Texture2D<float4> t0 : register(t0);

SamplerState s0_s : register(s0);

cbuffer cb0 : register(b0)
{
  float4 cb0[2];
}




// 3Dmigoto declarations
#define cmp -


void main(
  float v0 : TEXCOORD10,
  float4 v1 : TEXCOORD0,
  float4 v2 : TEXCOORD1,
  float4 v3 : TEXCOORD4,
  float4 v4 : TEXCOORD6,
  float4 v5 : TEXCOORD5,
  uint v6 : SV_IsFrontFace0,
  out float4 o0 : SV_Target0,
  out float4 o1 : SV_Target1,
  out float4 o2 : SV_Target2)
{
  float4 r0,r1;
  uint4 bitmask, uiDest;
  float4 fDest;

  r0.xyz = t0.SampleBias(s0_s, v1.zw, 0).xyz;
  r1.xyz = t0.SampleBias(s0_s, v1.xy, 0).xyz;
  // Red is rebuilt per flipbook frame, before the frames are blended.
  const float3 flame = lerp(RebuildClippedRed(r1.xyz, FIRE_GREEN_RATIO), RebuildClippedRed(r0.xyz, FIRE_GREEN_RATIO), v0.x);
  r0.xyzw = -r1.xyzx + r0.xyzx;
  r0.xyzw = v0.xxxx * r0.xyzw + r1.xyzx;
  r0.xyz = flame;
  r0.xyz = r0.xyz * v2.xyz + cb0[1].xyz;
  r0.w = v2.w * r0.w;
  r0.xyz = v3.www * r0.xyz;
  o0.xyz = r0.xyz * r0.www;
  o0.w = 0;
  o1.xyzw = float4(0,0,0,0);
  o2.xyzw = float4(0,0,0,0);
  return;
}