#ifndef SRC_GAMES_BATMANAC_TONEMAP_HLSLI_
#define SRC_GAMES_BATMANAC_TONEMAP_HLSLI_

// Tonemap uber pass: DOF and bloom in linear, then pow(1 / 2.2), min(1) and a 16^3 LUT.
// The HDR tone mappers roll off the max channel past BRIDGE_ANCHOR, grade through the LUT, then scale back.

#include "../depth_of_field/bokeh_dof.hlsli"
#include "../../../shaders/tonemap/c_infinity_rolloff.hlsl"

// Linear max channel where the bridge's roll-off into the LUT starts. Below it, the roll-off and its inverse are the
// identity. The roll-off is Musa's CInfinityRollOff.
#define BRIDGE_ANCHOR 0.375f

Texture2D<float4> t3 : register(t3);
Texture2D<float4> t2 : register(t2);
Texture2D<float4> t1 : register(t1);
Texture2D<float4> t0 : register(t0);
// Bokeh depth of field: the half-resolution far and near layers, and the blur radii that reach each tile.
Texture2D<float4> bokeh_far_texture : register(t4);
Texture2D<float4> bokeh_near_texture : register(t5);
Texture2D<float4> bokeh_tile_radii : register(t6);
SamplerState bokeh_sampler : register(s4);
SamplerState s3_s : register(s3);
SamplerState s2_s : register(s2);
SamplerState s1_s : register(s1);
SamplerState s0_s : register(s0);

cbuffer cb2 : register(b2) {
  float4 cb2[2];
}

// Vanilla's 2D-strip addressing of the 16^3 LUT. Input and output are encoded, and the input must be in [0, 1].
float3 SampleLut(Texture2D<float4> lut, SamplerState lut_sampler, float3 encoded) {
  float blue_slice = floor(encoded.b * 14.9999f);
  float2 uv = float2(blue_slice * 0.0625f + encoded.r * 0.05859375f, encoded.g * 0.9375f);
  float3 lower = lut.Sample(lut_sampler, uv + float2(0.001953125f, 0.03125f)).rgb;
  float3 upper = lut.Sample(lut_sampler, uv + float2(0.064453125f, 0.03125f)).rgb;
  return lerp(lower, upper, encoded.b * 15.f - blue_slice);
}

// The HDR tone mappers drop garbage pixels. Other negatives reach the DOF and the max(0) after the bloom, as in
// Vanilla.
float3 DropGarbage(float3 scene) {
  return (RENODX_TONE_MAP_TYPE != renodx::draw::TONE_MAP_TYPE_VANILLA && IsGarbageColor(scene)) ? 0.f : scene;
}

// Adds the bloom (a thresholded bright pass) in linear light, then grades and renders. max(0) keeps the scene's
// negatives out of the 2.2 encode.
float4 GradeAndRender(float3 untonemapped, float3 bloom, Texture2D<float4> lut, SamplerState lut_sampler) {
  untonemapped = max(0, untonemapped + bloom * CUSTOM_BLOOM);

  [branch]
  if (RENODX_TONE_MAP_TYPE == renodx::draw::TONE_MAP_TYPE_VANILLA) {
    float3 graded_encoded = SampleLut(lut, lut_sampler, min(1.f, renodx::color::gamma::Encode(untonemapped, 2.2f)));
    return float4(RenderEncoded(graded_encoded), dot(graded_encoded, float3(0.299f, 0.587f, 0.114f)));
  } else {
    // Roll off and scale back in linear. Only the LUT's input and output are 2.2-encoded.
    float sdr_scale = renodx::tonemap::c_infinity_rolloff::ComputeMaxChannelScale(untonemapped, 1.f, BRIDGE_ANCHOR);
    float3 sdr = saturate(renodx::color::gamma::Encode(untonemapped * sdr_scale, 2.2f));
    float3 graded_sdr_linear = lerp(renodx::color::gamma::Decode(sdr, 2.2f),
                                    renodx::color::gamma::DecodeSafe(SampleLut(lut, lut_sampler, sdr), 2.2f),
                                    RENODX_COLOR_GRADE_STRENGTH);
    float3 graded_encoded = renodx::color::gamma::EncodeSafe(graded_sdr_linear / sdr_scale, 2.2f);

    return float4(RenderEncoded(graded_encoded), dot(min(1.f, graded_encoded), float3(0.299f, 0.587f, 0.114f)));
  }
}

// Blends the bokeh layers over the sharp scene: the far layer by the pixel's own blur, then the near layer by its
// coverage.
float3 CompositeBokeh(float3 scene, float depth, float2 scene_uv, float4 focus, float4 blur_limits) {
  uint2 scene_size, half_size;
  t0.GetDimensions(scene_size.x, scene_size.y);
  bokeh_far_texture.GetDimensions(half_size.x, half_size.y);
  const float2 pixel = scene_uv * scene_size;
  const float4 tile_radii = bokeh_tile_radii.Load(int3(pixel / BOKEH_TILE_SIZE, 0));
  scene = IsUnusableColor(scene) ? 0.f : scene;
  [branch]
  if (max(-tile_radii.x, tile_radii.y) > BOKEH_SHARP_RADIUS) {
    const float radius = SignedBlur(depth, cb2[1], focus, blur_limits) * BokehMaxRadius(scene_size.y);
    const float2 half_uv = pixel * 0.5f / half_size;
    // Texels of surfaces in focus hold no color and no alpha, so they do not mix into the blur beside them.
    const float4 far_layer = bokeh_far_texture.SampleLevel(bokeh_sampler, half_uv, 0);
    if (far_layer.a > 0.f) {
      scene = lerp(scene, far_layer.rgb / far_layer.a, BokehBlend(radius));
    }
    const float4 near_layer = bokeh_near_texture.SampleLevel(bokeh_sampler, half_uv, 0);
    if (near_layer.a > 0.f) {
      scene = lerp(scene, near_layer.rgb / near_layer.a, max(near_layer.a, BokehBlend(-radius)));
    }
  }
  return scene;
}

// focus holds the focus distance, scale and exponent of the blur curve. blur_limits holds the near and far maximums.
// dof_offset is the blurred image's tap offset, which is in a different cb0 register per variant.
float4 TonemapUberPass(float2 scene_uv, float2 downsampled_uv, float4 focus, float4 blur_limits, float2 dof_offset) {
  float depth = t0.SampleLevel(s0_s, scene_uv, 0).w;
  float3 scene = DropGarbage(t0.Sample(s0_s, scene_uv).rgb);
  // The blurred image stores color and blur amount / 4.
  float4 blurred = t1.Sample(s1_s, downsampled_uv + dof_offset * float2(2, -2));
  float blurred_amount;
  [branch]
  if (CUSTOM_DOF_BOKEH != 0.f) {
    // The blurred image's alpha then holds only the stock motion blur, which Depth of Field does not scale.
    scene = CompositeBokeh(scene, depth, scene_uv, focus, blur_limits);
    blurred_amount = saturate(4 * blurred.a);
  } else {
    // Depth of field. Take the larger of this pixel's doubled blur and the blurred image's, then lerp toward the blurred
    // image.
    float blur = BlurAmount(FocusOffset(depth, cb2[1], focus.x), focus, blur_limits);
    blurred_amount = saturate(max(2 * blur, 4 * blurred.a) * CUSTOM_DOF);
  }
  return GradeAndRender(lerp(scene, blurred.rgb * 4.f, blurred_amount), t2.Sample(s2_s, downsampled_uv).rgb, t3, s3_s);
}

#endif  // SRC_GAMES_BATMANAC_TONEMAP_HLSLI_
