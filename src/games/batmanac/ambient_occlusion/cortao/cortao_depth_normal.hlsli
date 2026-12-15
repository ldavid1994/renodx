// Rebuilds the view-space normal that CORTAO reads at a pixel from the depth buffer. Along each screen axis, uses the
// edge to the neighbor with the smaller depth step. The result is in the main pass's view space (x right, y up, the
// camera looking down -z).

// Far enough that a neighbor on the far plane loses every depth step comparison, while its edge stays finite.
static const float CORTAO_NORMAL_FAR_DEPTH = 1e7f;

float3 CortaoDepthViewPosition(Texture2D<float> depth_buffer, int2 pixel, float2 inverse_resolution, float depth_scale, float depth_offset, float4 unproject_params) {
  const float device_depth = depth_buffer.Load(int3(pixel, 0));
  // The depth of a cleared far-plane pixel, matching the prepass's test.
  const float far_plane_depth = float(depth_scale < 0.f);
  const float inverse_depth = device_depth * depth_scale + depth_offset;
  // Treat a nonpositive inverse depth, or a depth beyond CORTAO_NORMAL_FAR_DEPTH, as far.
  const float linear_depth = (device_depth == far_plane_depth || inverse_depth <= 1.f / CORTAO_NORMAL_FAR_DEPTH ? CORTAO_NORMAL_FAR_DEPTH : 1.f / inverse_depth);
  const float2 direction = ((float2(pixel) + 0.5f) * inverse_resolution) * unproject_params.xy + unproject_params.zw;
  return float3(direction * linear_depth, -linear_depth);
}

float3 CortaoDepthNormal(Texture2D<float> depth_buffer, int2 pixel, uint2 resolution, float depth_scale, float depth_offset, float4 unproject_params) {
  const float2 inverse_resolution = 1.f / float2(resolution);
  const int2 last_pixel = int2(resolution) - 1;
  const float3 center = CortaoDepthViewPosition(depth_buffer, pixel, inverse_resolution, depth_scale, depth_offset, unproject_params);
  const float3 left = CortaoDepthViewPosition(depth_buffer, max(pixel - int2(1, 0), 0), inverse_resolution, depth_scale, depth_offset, unproject_params);
  const float3 right = CortaoDepthViewPosition(depth_buffer, min(pixel + int2(1, 0), last_pixel), inverse_resolution, depth_scale, depth_offset, unproject_params);
  const float3 up = CortaoDepthViewPosition(depth_buffer, max(pixel - int2(0, 1), 0), inverse_resolution, depth_scale, depth_offset, unproject_params);
  const float3 down = CortaoDepthViewPosition(depth_buffer, min(pixel + int2(0, 1), last_pixel), inverse_resolution, depth_scale, depth_offset, unproject_params);
  // At the screen's edge, the clamped neighbor is the center itself, so its zero step must lose.
  const float left_step = (pixel.x > 0 ? abs(center.z - left.z) : CORTAO_NORMAL_FAR_DEPTH);
  const float right_step = (pixel.x < last_pixel.x ? abs(right.z - center.z) : CORTAO_NORMAL_FAR_DEPTH);
  const float up_step = (pixel.y > 0 ? abs(center.z - up.z) : CORTAO_NORMAL_FAR_DEPTH);
  const float down_step = (pixel.y < last_pixel.y ? abs(down.z - center.z) : CORTAO_NORMAL_FAR_DEPTH);
  const float3 rightward = (right_step < left_step ? right - center : center - left);
  const float3 downward = (down_step < up_step ? down - center : center - up);
  return normalize(cross(downward, rightward));
}
