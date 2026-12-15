// Bloom bright pass 0x25455918: five taps of the DOF blur target, scaled, thresholded and squared, capped at 8.
// The blur target is now float, so cap the taps at 1 here as its UNORM format did. Vanilla caps per channel. Otherwise
// cap by the largest channel, so red fire blooms red instead of turning yellow.

#include "../shared.h"

Texture2D<float4> t0 : register(t0);
SamplerState s0_s : register(s0);

cbuffer cb0 : register(b0) {
  float4 cb0[2];
}

float4 CapTap(float4 tap) {
  if (RENODX_TONE_MAP_TYPE == renodx::draw::TONE_MAP_TYPE_VANILLA) return saturate(tap);
  const float3 color = max(0.f, tap.rgb);
  return float4(color / max(1.f, renodx::math::Max(color)), saturate(tap.a));
}

void main(
    float4 v0: TEXCOORD0,
    float4 v1: TEXCOORD1,
    float2 v2: TEXCOORD2,
    out float4 o0: SV_Target0) {
  float4 r0 = CapTap(t0.Sample(s0_s, v0.xy))
              + CapTap(t0.Sample(s0_s, v0.zw))
              + CapTap(t0.Sample(s0_s, v1.xy))
              + CapTap(t0.Sample(s0_s, v1.zw))
              + CapTap(t0.Sample(s0_s, v2.xy));
  r0.xyz = cb0[1].xyz * r0.xyz;
  o0.w = 0.2f * r0.w;
  // Outside Vanilla, the caps at 8 scale the whole color to keep its hue.
  if (RENODX_TONE_MAP_TYPE == renodx::draw::TONE_MAP_TYPE_VANILLA) {
    r0.xyz = min(8.f, 0.8f * r0.xyz);
  } else {
    r0.xyz = 0.8f * r0.xyz;
    r0.xyz /= max(1.f, renodx::math::Max(r0.xyz) / 8.f);
  }
  r0.xyz = max(0, cb0[1].www + r0.xyz);
  // Outside Vanilla, square by scaling with the largest channel. Squaring each channel would square the glow's
  // saturation once nothing clips.
  if (RENODX_TONE_MAP_TYPE == renodx::draw::TONE_MAP_TYPE_VANILLA) {
    o0.xyz = min(8.f, r0.xyz * r0.xyz);
  } else {
    const float max_channel = renodx::math::Max(r0.xyz);
    o0.xyz = r0.xyz * min(max_channel, renodx::math::DivideSafe(8.f, max_channel, 0.f));
  }
}
