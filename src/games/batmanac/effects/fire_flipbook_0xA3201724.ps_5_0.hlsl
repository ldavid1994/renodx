// Particle explosion flipbook (Exp-test, museum and theatre explosions) 0xA3201724: flipbook texture times the particle
// color. Outside Vanilla, rebuild the texture's clipped red before applying the particle color.

#include "../common.hlsli"

Texture2D<float4> t1 : register(t1);

Texture2D<float4> t0 : register(t0);

SamplerState s1_s : register(s1);

SamplerState s0_s : register(s0);

cbuffer cb0 : register(b0)
{
  float4 cb0[2];
}




// 3Dmigoto declarations
#define cmp -


void main(
  float2 v0 : TEXCOORD0,
  float4 v1 : TEXCOORD1,
  float4 v2 : TEXCOORD4,
  float4 v3 : TEXCOORD6,
  float4 v4 : TEXCOORD5,
  uint v5 : SV_IsFrontFace0,
  out float4 o0 : SV_Target0,
  out float4 o1 : SV_Target1,
  out float4 o2 : SV_Target2)
{
  float4 r0;
  uint4 bitmask, uiDest;
  float4 fDest;

  r0.xyz = t0.SampleBias(s0_s, v0.xy, 0).xyz;
  r0.xyz = RebuildClippedRed(r0.xyz, EXPLOSION_SET_GREEN_RATIO);
  r0.xyz = r0.xyz * v1.xyz + cb0[1].xyz;
  o0.xyz = r0.xyz * v2.www + v2.xyz;
  r0.x = t1.SampleBias(s1_s, v0.xy, 0).x;
  o0.w = v1.w * r0.x;
  o1.xyzw = float4(0,0,0,0);
  o2.xyzw = float4(0,0,0,0);
  return;
}