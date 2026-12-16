#ifndef SRC_GAMES_BATMANAC_DEPTH_OF_FIELD_BOKEH_DOF_HLSLI_
#define SRC_GAMES_BATMANAC_DEPTH_OF_FIELD_BOKEH_DOF_HLSLI_

// Bokeh depth of field shared by its compute passes and the tonemap uber pass: the stock blur curve, and the radius,
// tile and blend constants. Radii are in full-resolution pixels.

#include "../common.hlsli"

// Full-resolution pixels per tile side. One thread group of the half-resolution passes covers one tile.
#define BOKEH_TILE_SIZE 16
// Mip levels of the prefiltered near and far textures.
#define BOKEH_MIP_COUNT 4
// Radius of a full blur at Depth of Field 50, as a share of the height.
#define BOKEH_RADIUS_HEIGHT_RATIO (11.f / 1080.f)
// The blur fades in between these radii. At or below the first one, the pixel stays sharp.
#define BOKEH_SHARP_RADIUS 0.5f
#define BOKEH_FULL_RADIUS 2.f
// Smallest radius of a tile without a blurred pixel on that side of the focus plane.
#define BOKEH_NO_RADIUS 65504.f

// Converts the depth buffer value (scene alpha) to view distance with cb2[1], then to the distance from the focus plane.
// Negative is in front of it.
float FocusOffset(float depth, float4 depth_terms, float focus_distance) {
  return 1 / (depth * depth_terms.z - depth_terms.w) - focus_distance;
}

// Stock blur amount. focus holds the focus distance, scale and exponent, and blur_limits the near and far maximums.
float BlurAmount(float focus_offset, float4 focus, float4 blur_limits) {
  float blur = pow(focus.y * abs(focus_offset), focus.z);
  float max_blur = (focus_offset < 0) ? blur_limits.x : blur_limits.y;
  return min(max_blur, blur);
}

// Share of the maximum radius that a depth is blurred by, negative in front of the focus plane. The curve keeps light
// blurs small: the stock uber pass mixes a lightly blurred pixel with the sharp one, which a small radius matches.
float SignedBlur(float depth, float4 depth_terms, float4 focus, float4 blur_limits) {
  float focus_offset = FocusOffset(depth, depth_terms, focus.x);
  return pow(saturate(BlurAmount(focus_offset, focus, blur_limits)), 1.5f) * sign(focus_offset);
}

// Radius of a full blur on a scene of this height.
float BokehMaxRadius(float scene_height) {
  return BOKEH_RADIUS_HEIGHT_RATIO * scene_height * CUSTOM_DOF;
}

// Largest far (x) and near (y) blur of the 2x2 pixels under a half-resolution texel, as shares of the maximum radius.
// The blur only grows with the distance from the focus plane, so the two outer depths hold both.
float2 LargestBlur(Texture2D<float4> scene, SamplerState clamp_sampler, uint2 texel, float4 depth_terms, float4 focus, float4 blur_limits) {
  uint2 scene_size;
  scene.GetDimensions(scene_size.x, scene_size.y);
  const float4 depths = scene.GatherAlpha(clamp_sampler, (texel * 2 + 1) / (float2)scene_size);
  const float first = SignedBlur(min(min(depths.x, depths.y), min(depths.z, depths.w)), depth_terms, focus, blur_limits);
  const float last = SignedBlur(max(max(depths.x, depths.y), max(depths.z, depths.w)), depth_terms, focus, blur_limits);
  return max(0.f, float2(max(first, last), -min(first, last)));
}

// Share of the bokeh in a pixel blurred by this radius.
float BokehBlend(float radius) {
  return smoothstep(BOKEH_SHARP_RADIUS, BOKEH_FULL_RADIUS, radius);
}

// Detects pixels that must not spread into the blur: garbage and NaN. Tests the bits for NaN, since fxc removes a
// floating-point test.
bool IsUnusableColor(float3 color) {
  return IsGarbageColor(color) || any((asuint(color) & 0x7FFFFFFF) > 0x7F800000);
}

#endif  // SRC_GAMES_BATMANAC_DEPTH_OF_FIELD_BOKEH_DOF_HLSLI_
