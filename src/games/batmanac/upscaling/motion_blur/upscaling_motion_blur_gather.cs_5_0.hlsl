// Last motion blur pass: McGuire's reconstruction filter (2012) with Guertin's improvements (2014) and Jimenez's
// refinements (2014).
// Each pixel gathers symmetric pairs of taps along the longest half-vector of its tile's neighborhood. These find the
// foreground that blurs over the pixel, which is a nearer surface, or a faster one on the same surface, whose swept
// path crosses it. Jimenez's depth shares classify the taps, and the coverage has a soft edge one pixel wide.
// The part that a pair leaves uncovered shows the pixel's own blur, read at the same offsets both ways along the
// pixel's own half-vector. This covers its surface and what lies behind it, as far as that blur reaches. A side hidden
// by a nearer surface uses the other side instead (Jimenez's mirror).
// A slow surface therefore blurs the same in a fast tile and a slow one, and the surface behind a blurred edge is
// sampled where it is visible. The center counts as one more tap. The average of the taps sets the blur's opacity.

#include "./upscaling_motion_blur.hlsli"

// The upscaler's output, linear HDR.
Texture2D<float4> upscaler_output_texture : register(t0);
Texture2D<float2> neighbor_max_texture : register(t3);
RWTexture2D<float4> blurred_output : register(u0);

// Returns the upscaler's output at a pixel without negative or non-finite channels, matching the composite.
float3 OutputColor(int2 pixel) {
  const float3 color = upscaler_output_texture.Load(int3(pixel, 0)).rgb;
  return (isfinite(color) ? max(0.f, color) : 0.f);
}

// Returns a tap's background (x) and foreground (y) shares relative to the center. They sum to 1 and cross over within
// a band of 5% of the nearer distance.
float2 DepthShares(float center_distance, float tap_distance) {
  const float behind = (tap_distance - center_distance) / (0.05f * min(center_distance, tap_distance));
  return saturate(0.5f + float2(behind, -behind));
}

// Returns how much a blur along half-vector v from one point covers another point at offset. 1 where the swept path
// crosses that point's pixel, fading to 0 at the next pixel's center.
float Coverage(float2 offset, float2 v) {
  const float along = (dot(v, v) > 0.f ? clamp(dot(offset, v) / dot(v, v), -1.f, 1.f) : 0.f);
  const float2 miss = abs(offset - along * v);
  return saturate(2.f * (1.f - max(miss.x, miss.y)));
}

// A tap: its color, its reach, its depth shares relative to the center, how much its blur covers the center (x) and how
// much the center's blur covers it (y).
struct Tap {
  float3 color;
  float reach;
  float2 depth_shares;
  float2 coverage;
};

Tap ReadTap(int2 pixel, float2 offset, int2 last_pixel, float2 screen_size, float center_distance, float2 center_vector) {
  const int2 position = clamp(int2(round(float2(pixel) + offset)), 0, last_pixel);
  // Offset from the center to the pixel that the tap reads, after rounding and clamping.
  const float2 tap_offset = float2(position - pixel);
  const float2 tap_vector = BlurHalfVector(position, screen_size);
  Tap tap;
  tap.color = OutputColor(position);
  tap.reach = length(tap_vector);
  tap.depth_shares = DepthShares(center_distance, ViewDistance(upscaler_depth_texture.Load(int3(position, 0))));
  tap.coverage = float2(Coverage(-tap_offset, tap_vector), Coverage(tap_offset, center_vector));
  return tap;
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
  const float center_reach = length(center_vector);
  const float center_distance = ViewDistance(upscaler_depth_texture.Load(int3(pixel, 0)));
  // Interleaved gradient noise. Offsets the taps per pixel to avoid a repeating step pattern.
  const float noise = frac(52.9829189f * frac(dot(float2(pixel), float2(0.06711056f, 0.00583715f))));
  const int2 last_pixel = int2(width, height) - 1;
  const uint pair_count = uint(CUSTOM_MOTION_BLUR_TAPS - 1.f) / 2u;
  // The center counts as one tap.
  float3 total = center_color;
  [loop]
  for (uint pair = 0u; pair < pair_count; ++pair) {
    // Space the taps away from the center (McGuire).
    const float t = (float(pair) + 0.5f + noise) / float(pair_count + 1u);
    float3 foreground_sum = 0.f;
    float foreground_weight = 0.f;
    [unroll]
    for (uint side = 0u; side < 2u; ++side) {
      const Tap tap = ReadTap(pixel, neighbor_max * (side == 0u ? -t : t), last_pixel, screen_size, center_distance, center_vector);
      const float in_front = saturate(2.f * tap.depth_shares.y - 1.f);
      const float same_surface = 1.f - abs(tap.depth_shares.x - tap.depth_shares.y);
      const float foreground = tap.coverage.x * (in_front + same_surface * saturate(tap.reach - center_reach));
      foreground_sum += tap.color * foreground;
      foreground_weight += foreground;
    }
    float3 rest = center_color;
    // Offsets under half a pixel round to the center.
    [branch]
    if (foreground_weight < 2.f && center_reach * t >= 0.5f) {
      float3 visible_sum = 0.f;
      float visible_weight = 0.f;
      [unroll]
      for (uint side = 0u; side < 2u; ++side) {
        const Tap own_tap = ReadTap(pixel, center_vector * (side == 0u ? -t : t), last_pixel, screen_size, center_distance, center_vector);
        // A nearer surface hides the pixel's own surface there, and a faster part of the same surface that blurs over
        // the pixel is foreground. The neighborhood's taps handle both cases.
        const float in_front = saturate(2.f * own_tap.depth_shares.y - 1.f);
        const float same_surface = 1.f - abs(own_tap.depth_shares.x - own_tap.depth_shares.y);
        const float visible = 1.f - saturate(in_front + same_surface * saturate(own_tap.reach - center_reach) * own_tap.coverage.x);
        visible_sum += visible * (own_tap.color * own_tap.coverage.y + center_color * (1.f - own_tap.coverage.y));
        visible_weight += visible;
      }
      // Jimenez's mirror: a side hidden by the nearer surface uses the other side's value.
      if (visible_weight > 0.f) {
        rest = visible_sum / visible_weight;
      }
    }
    total += foreground_sum + rest * (2.f - foreground_weight);
  }
  blurred_output[pixel] = float4(total / float(1u + 2u * pair_count), 1.f);
}
