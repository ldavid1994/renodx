// The motion blur's last pass: McGuire's reconstruction filter (2012) with Guertin's improvements (2014). Each pixel
// gathers symmetric pairs of taps along its tile neighborhood's longest half-vector, every other pair along its own when
// that is half a pixel or longer, weighted by which of the two surfaces is in front and how far each one's blur reaches.

#include "./upscaling_motion_blur.hlsli"

// The upscaler's output, linear HDR.
Texture2D<float4> upscaler_output_texture : register(t0);
Texture2D<float2> neighbor_max_texture : register(t3);
RWTexture2D<float4> blurred_output : register(u0);

// The upscaler's output at a pixel, without negative or non-finite channels, as the composite takes it.
float3 OutputColor(int2 pixel) {
  const float3 color = upscaler_output_texture.Load(int3(pixel, 0)).rgb;
  return (isfinite(color) ? max(0.f, color) : 0.f);
}

// 1 where the surface at distance a is in front of the one at b, fading to 0 over 5% of the nearer distance behind it.
float SoftDepthCompare(float a, float b) {
  return saturate(1.f - (a - b) / (0.05f * min(a, b)));
}

// How much of a blur of the given reach covers a point at the given distance: a cone, and a cylinder with a soft edge.
float Cone(float distance, float reach) {
  return saturate(1.f - distance / reach);
}
float Cylinder(float distance, float reach) {
  return 1.f - smoothstep(0.95f * reach, 1.05f * reach, distance);
}

[numthreads(8, 8, 1)]
void main(uint3 dispatch_thread_id: SV_DispatchThreadID) {
  uint width, height;
  upscaler_output_texture.GetDimensions(width, height);
  if (dispatch_thread_id.x >= width || dispatch_thread_id.y >= height) return;

  const int2 pixel = int2(dispatch_thread_id.xy);
  const float2 screen_size = float2(width, height);
  const float3 center_color = OutputColor(pixel);
  const float2 neighbor_max = neighbor_max_texture.Load(int3(dispatch_thread_id.xy / uint(motion_blur_tile_size), 0));
  if (dot(neighbor_max, neighbor_max) < 0.25f) {
    blurred_output[pixel] = float4(center_color, 1.f);
    return;
  }

  const float2 center_vector = BlurHalfVector(pixel, screen_size);
  const float center_reach = max(length(center_vector), 0.5f);
  const float center_distance = ViewDistance(upscaler_depth_texture.Load(int3(pixel, 0)));
  const bool alternates = length(center_vector) >= 0.5f;
  // Interleaved gradient noise: offsets the taps per pixel without a repeating pattern of steps.
  const float noise = frac(52.9829189f * frac(dot(float2(pixel), float2(0.06711056f, 0.00583715f))));
  const int2 last_pixel = int2(width, height) - 1;
  const uint pair_count = uint(CUSTOM_MOTION_BLUR_TAPS - 1.f) / 2u;

  // The kernel's weight at distance 0 on its own surface (both depth compares, cones and cylinders 1): the center never
  // weighs less than a tap on the same surface.
  float total_weight = 4.f;
  float3 total_color = center_color * total_weight;
  [loop]
  for (uint pair = 0u; pair < pair_count; ++pair) {
    const float2 direction = ((alternates && (pair & 1u) != 0u) ? center_vector : neighbor_max);
    // Spaced away from the center (McGuire); a tap that still rounds onto the center pixel is left out, which already
    // counts with its own weight.
    const float t = (float(pair) + 0.5f + noise) / float(pair_count + 1u);
    for (int side = -1; side <= 1; side += 2) {
      const int2 tap = clamp(int2(round(float2(pixel) + direction * (t * side))), 0, last_pixel);
      if (all(tap == pixel)) continue;
      // The distance to the pixel the tap reads, after rounding and clamping.
      const float tap_distance = length(float2(tap - pixel));
      const float tap_reach = max(length(BlurHalfVector(tap, screen_size)), 0.5f);
      const float tap_view_distance = ViewDistance(upscaler_depth_texture.Load(int3(tap, 0)));
      const float foreground = SoftDepthCompare(tap_view_distance, center_distance);
      const float background = SoftDepthCompare(center_distance, tap_view_distance);
      const float weight = foreground * Cone(tap_distance, tap_reach) + background * Cone(tap_distance, center_reach)
                           + Cylinder(tap_distance, tap_reach) * Cylinder(tap_distance, center_reach) * 2.f;
      total_weight += weight;
      total_color += OutputColor(tap) * weight;
    }
  }
  blurred_output[pixel] = float4(total_color / total_weight, 1.f);
}
