// Flickering lamp 0xEDCA5465 (opaque emissive): three zoomed samples of a pattern texture, scrolled by a flicker
// texture, over a base glow, floored at 0.15. The color clamp at 1 rolls off above white outside Vanilla.

#include "./common.hlsli"

Texture2D<float4> t3 : register(t3);
Texture2D<float4> t2 : register(t2);
Texture2D<float4> t1 : register(t1);
Texture2D<float4> t0 : register(t0);
SamplerState s3_s : register(s3);
SamplerState s2_s : register(s2);
SamplerState s1_s : register(s1);
SamplerState s0_s : register(s0);

cbuffer cb0 : register(b0) {
  float4 cb0[11];
}

void main(
    float4 v0: COLOR0,
    float4 v1: TEXCOORD0,
    float4 v2: TEXCOORD6,
    float4 v3: TEXCOORD5,
    uint v4: SV_IsFrontFace0,
    out float4 o0: SV_Target0,
    out float4 o1: SV_Target1,
    out float4 o2: SV_Target2) {
  float2 uv = v1.xy;
  float flicker_slow = t1.SampleBias(s1_s, uv * float2(9.99999997e-007f, 0.0500000007f) + cb0[2].xy, 0).x;
  float2 flicker_fast = t1.SampleBias(s1_s, uv * float2(9.99999975e-006f, 1.f) + cb0[1].xy, 0).xy;
  float flicker = flicker_fast.x + flicker_slow;

  // Each pattern sample zooms the texture about its center by a flicker-driven scale.
  float2 zoom = flicker_slow * float2(-0.0999999717f, -0.150000036f) + float2(0.649999976f, 0.800000012f);
  float pattern = t3.SampleBias(s3_s, uv * zoom + 0.5f * (1.f - zoom), 0).y;
  pattern = cb0[10].x * (pattern - 1.f) + 1.f;
  zoom = flicker * float2(-0.100000031f, -0.399999976f) + float2(1.20000005f, 1.29999995f);
  pattern *= t3.SampleBias(s3_s, uv * zoom + 0.5f * (1.f - zoom), 0).x;
  zoom = flicker_fast.x * float2(0.0999999717f, 0.100000016f) + float2(0.850000024f, 0.699999988f);
  pattern *= t3.SampleBias(s3_s, uv * zoom + 0.5f * (1.f - zoom), 0).z;

  float4 ramp = flicker * float4(0.200000003f, 9.f, 3.79999995f, 2.3499999f)
                + float4(1.20000005f, 1.f, 0.699999988f, 0.150000006f);
  float3 glow = t2.SampleBias(s2_s, uv * 0.5f + cb0[3].xy, 0).xyz * flicker_fast.y * ramp.yzw;
  float base = 1.f - t0.SampleBias(s0_s, uv * 0.800000012f + 0.100000001f, 0).x * ramp.x;
  float3 color = max(0.150000006f, pattern * glow + base);

  o0.xyz = ClampGlow(color) + cb0[0].xyz;
  o0.w = 1;
  o1 = 0;
  o2 = 0;
}
