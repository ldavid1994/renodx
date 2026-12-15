// Puddle reflection 0x46DC3071 (translucent): a reflection cube map seen through two scrolled normal maps and weighted
// by a bluish fresnel ramp. It is scaled by a mask times the reflection power (cb0[16].z) and desaturated (cb0[16].w).
// Only Vanilla clamps the color at 1.

#include "../common.hlsli"

Texture2D<float4> t4 : register(t4);
Texture2D<float4> t3 : register(t3);
Texture2D<float4> t2 : register(t2);
TextureCube<float4> t1 : register(t1);
Texture2D<float4> t0 : register(t0);
SamplerState s4_s : register(s4);
SamplerState s3_s : register(s3);
SamplerState s2_s : register(s2);
SamplerState s1_s : register(s1);
SamplerState s0_s : register(s0);

cbuffer cb0 : register(b0) {
  float4 cb0[17];
}

void main(
    float4 v0: TEXCOORD10,
    float4 v1: TEXCOORD11,
    float4 v2: COLOR0,
    float4 v3: TEXCOORD0,
    float4 v4: TEXCOORD4,
    float4 v5: TEXCOORD6,
    float4 v6: TEXCOORD5,
    uint v7: SV_IsFrontFace0,
    out float4 o0: SV_Target0,
    out float4 o1: SV_Target1,
    out float4 o2: SV_Target2) {
  float2 bump_uv = cb0[14].w * v3.xy * 0.699999988f;
  float3 bump = normalize(t0.SampleBias(s0_s, bump_uv + cb0[10].xy, 0).xyz * float3(1.f, 1.f, 5.f)
                          + t0.SampleBias(s0_s, bump_uv + cb0[11].xy, 0).xyz * float3(1.f, 1.f, 5.f));

  float3 view = normalize(v5.xyz);
  float fresnel = max(9.99999997e-007f, saturate(1.f - view.z));
  fresnel *= fresnel;
  float3 ramp = fresnel * float3(0.449999988f, 1.20000005f, 1.70000005f)
                + float3(0.0500000007f, 0.300000012f, 0.300000012f);

  // Transform the tangent-space reflection vector into the cube map's space with the vertex's tangent basis.
  float3 reflected = bump * dot(bump, view) * 2.f - view;
  float3 tangent = normalize(v0.xyz);
  float3 normal = normalize(v1.xyz);
  float3 binormal = v1.w * cross(normal, tangent);
  float3 direction = cb0[4].xyz * dot(binormal, reflected) + cb0[3].xyz * dot(tangent, reflected)
                     + cb0[5].xyz * dot(normal, reflected);

  float3 reflection = ramp * t1.Sample(s4_s, direction).xyz;
  float strength = cb0[16].z * t2.SampleBias(s1_s, v3.xy, 0).x;
  float3 color = strength * (reflection - cb0[12].xyz) + cb0[12].xyz;
  float luma = dot(color, float3(0.300000012f, 0.589999974f, 0.109999999f));
  color = cb0[16].w * (luma - color) + color;
  o0.xyz = (ClampGlow(color) + cb0[9].xyz) * v4.w + v4.xyz;

  float ripple = t3.SampleBias(s2_s, cb0[13].xy + v3.xy, 0).x;
  o0.w = saturate(1.5f * t4.SampleBias(s3_s, ripple * 0.0333333351f + v3.xy, 0).x);
  o1 = 0;
  o2 = 0;
}
