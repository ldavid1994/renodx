#ifndef SRC_GAMES_BATMANAC_SHOCKWAVE_HLSLI_
#define SRC_GAMES_BATMANAC_SHOCKWAVE_HLSLI_

// Explosion shockwave mesh, shared by its vertex-factory variants. Two panned ring textures mask a streak, tinted by
// the mesh emitter's particle color (cb0[2]) and added premultiplied by its alpha.

#include "../common.hlsli"

Texture2D<float4> t2 : register(t2);
Texture2D<float4> t1 : register(t1);
Texture2D<float4> t0 : register(t0);
SamplerState s2_s : register(s2);
SamplerState s1_s : register(s1);
SamplerState s0_s : register(s0);

cbuffer cb0 : register(b0) {
  float4 cb0[6];
}

float3 Shockwave(float2 uv, float fog_scale) {
  float ring = t0.SampleBias(s0_s, uv * float2(6.f, 1.f) + cb0[3].xy, 0).y
               + t0.SampleBias(s0_s, uv * float2(0.400000006f, 1.f) + cb0[4].xy, 0).y;
  float streak_offset = ring * (t2.SampleBias(s2_s, uv, 0).x + 0.5f) * 0.5f + 0.200000003f;
  float ring_mask = saturate(1.f - 6.f * ring);

  float2 streak_uv = uv * float2(1.f, 0.5f) + float2(0.f, streak_offset) + float2(0.f, 0.300000012f);
  float streak = 7.f * t0.SampleBias(s0_s, streak_uv, 0).x;
  float3 tint = t1.SampleBias(s1_s, uv * float2(0.699999988f, 0.0500000007f) + cb0[5].xy, 0).xyz;
  float4 color = cb0[2] * (float4(tint, tint.x) * ring_mask * streak);

  return (ClampGlow(color.rgb) + cb0[1].xyz) * fog_scale * color.w;
}

#endif  // SRC_GAMES_BATMANAC_SHOCKWAVE_HLSLI_
