// Particle explosion flipbook (fx_Explosion2Big) 0xD4D57F45: flipbook texture times the particle color. Outside Vanilla
// the texture clipped red is rebuilt before the particle color.

#include "../common.hlsli"

Texture2D<float4> t2 : register(t2);

Texture2D<float4> t1 : register(t1);

Texture2D<float4> t0 : register(t0);

SamplerState s2_s : register(s2);

SamplerState s1_s : register(s1);

SamplerState s0_s : register(s0);

cbuffer cb2 : register(b2)
{
  float4 cb2[5];
}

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
  float4 r0,r1,r2;
  uint4 bitmask, uiDest;
  float4 fDest;

  r0.x = cmp(0 != cb2[4].x);
  if (r0.x != 0) {
    r0.yz = t0.Sample(s1_s, float2(0.0625,0)).xy;
    r0.w = cmp(v5.w != 1.000000);
    r0.z = v5.w + -r0.z;
    r0.y = r0.y * r0.z + v5.x;
    r1.x = r0.w ? r0.y : v5.x;
    r1.yz = v5.yw;
  }
  r0.xyz = r0.xxx ? r1.xyz : v5.xyw;
  r1.xyz = t1.SampleBias(s2_s, v1.xy, 0).xyz;
  r2.xyz = t1.SampleBias(s2_s, v1.zw, 0).xyz;
  // Red is rebuilt per flipbook frame, before the frames are blended.
  const float3 flame = lerp(RebuildClippedRed(r1.xyz, EXPLOSION_ANIM_GREEN_RATIO), RebuildClippedRed(r2.xyz, EXPLOSION_ANIM_GREEN_RATIO), v0.x);
  r2.xyzw = r2.xyzx + -r1.xyzx;
  r1.xyzw = v0.xxxx * r2.xyzw + r1.xyzx;
  r1.xyz = flame;
  r1.xyzw = v2.xyzw * r1.xyzw;
  r1.xyz = r1.xyz * float3(5,5,5) + cb0[1].xyz;
  r0.xy = r0.xy / r0.zz;
  r0.xy = r0.xy * cb2[0].xy + cb2[0].wz;
  r0.x = t2.SampleLevel(s0_s, r0.xy, 0).w;
  r0.x = r0.x * cb2[1].z + -cb2[1].w;
  r0.x = 1 / r0.x;
  r0.x = r0.x + -r0.z;
  r0.x = saturate(0.00800000038 * r0.x);
  r0.x = r1.w * r0.x;
  r0.yzw = v3.www * r1.xyz;
  o0.xyz = r0.yzw * r0.xxx;
  o0.w = 0;
  o1.xyzw = float4(0,0,0,0);
  o2.xyzw = float4(0,0,0,0);
  return;
}