// DOF blur 0x482C4A1D: last pass of the quarter-res blur, whose taps stock motion blur spreads along the motion vector.
// With the bokeh depth of field, alpha holds only the motion's part of the blur amount.

#include "../common.hlsli"

Texture2D<float4> t1 : register(t1);
Texture2D<float4> t0 : register(t0);
SamplerState s1_s : register(s1);
SamplerState s0_s : register(s0);

cbuffer cb0 : register(b0) {
  float4 cb0[9];
}

void main(
    float2 v0: TEXCOORD0,
    out float4 o0: SV_Target0) {
  // cb0[8].x is 0 without stock motion blur.
  float2 motion = (t0.Sample(s1_s, v0.xy).xy * 2 - 1) * cb0[8].x;
  float motion_amount = min(sqrt(dot(motion, motion)), 1);

  // cb0[0-3] hold each tap's offset for a still pixel, with its blur threshold in z. cb0[4-7] scale the motion instead.
  float4 sum = 0;
  float weight_sum = 0;
  float2 center = v0.xy + 0.5f * float2(cb0[1].x, cb0[2].y);
  [loop]
  for (int i = 0; i < 4; ++i) {
    float4 blurred = t1.Sample(s0_s, center + lerp(cb0[i].xy, cb0[i + 4].xy * motion, motion_amount));
    // Alpha stores 0.5 +/- half the blur, / 4. Taps in focus weigh little, so they do not bleed into the blur.
    float distance_from_focus = 2 * abs(blurred.a * 8 - 0.95f);
    float weight = max(max(saturate(distance_from_focus * distance_from_focus - cb0[i].z), 0.0001f), motion_amount);
    sum += float4(blurred.rgb, blurred.a * 8 - 1) * weight;
    weight_sum += weight;
  }
  sum /= weight_sum;

  // Only the blur in front of the focus plane reaches past its outline. cb0[8].y scales it.
  float near_amount = (CUSTOM_DOF_BOKEH != 0.f) ? 0.f : saturate(-sum.a) * cb0[8].y;
  o0 = float4(sum.rgb, near_amount + motion_amount);
}
