// Particle flame flipbook 0x43954DCD (MAIN1, Tendrils): flipbook texture times a green-heavy particle color. Outside
// Vanilla, the color uses the yellow hue that the original's clip gave it.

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
  r0.yzw = v1.xyz * r0.xyz + cb0[1].xyz;
  r0.yzw = YellowFireHue(r0.yzw);
  r0.x = v1.w * r0.x;
  r0.yzw = v2.www * r0.yzw;
  o0.xyz = r0.yzw * r0.xxx;
  o0.w = 0;
  o1.xyzw = float4(0,0,0,0);
  o2.xyzw = float4(0,0,0,0);
  return;
}