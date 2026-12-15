// GT-VBAO's main pass, with GTVBAO_SLICE_COUNT slices of GTVBAO_STEPS_PER_SIDE steps on each side.
// It uses XeGTAO's slices, steps, noise and depth-mip sampling, but replaces the horizon search with a visibility
// bitmask (Therrien, Levesque, Gilet 2023, "Screen Space Indirect Lighting with Visibility Bitmask").
// The bitmask has 32 sectors, uniform in angle across the hemisphere around the projected normal. A sample occludes the
// sectors between its front point and a point one thickness behind it along the view ray. A slice's visibility is its
// unoccluded share.

#include "./gtvbao_common.hlsli"
#include "../cortao/cortao_depth_normal.hlsli"

Texture2D<float> view_depth : register(t0);
Texture2D<float> depth_buffer : register(t1);
SamplerState point_clamp_sampler : register(s0);
RWTexture2D<uint> occlusion_term_output : register(u0);
RWTexture2D<unorm float> edges_output : register(u1);

static const uint GTVBAO_SECTOR_COUNT = 32u;

// XeGTAO's vaGTAO.hlsl noise: a Hilbert curve index drives the R2 sequence, advanced by the frame index with TAA.
float2 SpatioTemporalNoise(uint2 pixel, uint temporal_index) {
  const uint index = HilbertIndex(pixel.x, pixel.y) + 288u * (temporal_index % 64u);
  return frac(0.5f + index * float2(0.75487766624669276005f, 0.5698402909980532659114f));
}

// Returns the sectors between two angles from the view vector, with the hemisphere centered on the projected normal's
// angle. A sector counts when the range covers at least half of it.
// For a range of half a sector or more, those are exactly the sectors between its ends, rounded outwards at ties. A
// shorter range covers half of none.
uint OccludedSectors(float first_angle, float second_angle, float normal_angle) {
  const float2 sector_range = saturate((float2(min(first_angle, second_angle), max(first_angle, second_angle)) - normal_angle + XE_GTAO_PI_HALF) / XE_GTAO_PI) * GTVBAO_SECTOR_COUNT;
  if (sector_range.y - sector_range.x < 0.5f) return 0u;
  const uint first_sector = uint(ceil(sector_range.x - 0.5f));
  const uint sector_count = uint(floor(sector_range.y + 0.5f)) - first_sector;
  // In HLSL, a shift by 32 is a shift by 0.
  return (sector_count >= GTVBAO_SECTOR_COUNT ? 0xFFFFFFFFu : (((1u << sector_count) - 1u) << first_sector));
}

[numthreads(XE_GTAO_NUMTHREADS_X, XE_GTAO_NUMTHREADS_Y, 1)]
void main(uint2 pixel : SV_DispatchThreadID) {
  if (any(pixel >= uint2(consts.ViewportSize))) return;
  const float2 screen_position = (float2(pixel) + 0.5f) * consts.ViewportPixelSize;

  const float4 depths_up_left = view_depth.GatherRed(point_clamp_sampler, float2(pixel) * consts.ViewportPixelSize);
  const float4 depths_down_right = view_depth.GatherRed(point_clamp_sampler, float2(pixel) * consts.ViewportPixelSize, int2(1, 1));
  float view_z = depths_up_left.y;
  edges_output[pixel] = XeGTAO_PackEdges(XeGTAO_CalculateEdges(view_z, depths_up_left.x, depths_down_right.z, depths_up_left.z, depths_down_right.x));
  // The far plane, and depths beyond XeGTAO_ClampDepth's limit, get no occlusion.
  if (view_z >= 65504.f) {
    XeGTAO_OutputWorkingTerm(pixel, 1.f, 0.f, occlusion_term_output);
    return;
  }

  // The normal from depth looks down -z, while XeGTAO's view space looks down +z.
  const float3 depth_normal = CortaoDepthNormal(depth_buffer, int2(pixel), uint2(consts.ViewportSize), depth_scale, depth_offset,
                                                float4(consts.NDCToViewMul, consts.NDCToViewAdd));
  const float3 view_normal = float3(depth_normal.xy, -depth_normal.z);

  // XeGTAO's offset toward the camera, which compensates for FP32 depth imprecision.
  view_z *= 0.99999f;
  const float3 center_position = XeGTAO_ComputeViewspacePosition(screen_position, view_z, consts);
  const float3 view_vector = normalize(-center_position);
  const float effect_radius = consts.EffectRadius * XE_GTAO_DEFAULT_RADIUS_MULTIPLIER;
  const float2 noise = SpatioTemporalNoise(pixel, uint(consts.NoiseIndex));
  // Limit to a quarter of the viewport's height. Close to the camera, the radius would otherwise extend far beyond the
  // screen.
  const float screen_radius = min(effect_radius / (view_z * consts.NDCToViewMul_x_PixelSize.x), float(consts.ViewportSize.y) * 0.25f);
  // XeGTAO's first step, past the center pixel.
  float visibility = 0.f;
  const float min_step = 1.3f / screen_radius;

  [unroll]
  for (uint slice = 0u; slice < GTVBAO_SLICE_COUNT; ++slice) {
    const float phi = ((float(slice) + noise.x) / float(GTVBAO_SLICE_COUNT)) * XE_GTAO_PI;
    const float cos_phi = cos(phi);
    const float sin_phi = sin(phi);
    const float2 screen_direction = float2(cos_phi, -sin_phi) * screen_radius;
    const float3 direction = float3(cos_phi, sin_phi, 0.f);
    const float3 ortho_direction = direction - dot(direction, view_vector) * view_vector;
    const float3 axis = normalize(cross(ortho_direction, view_vector));
    const float3 projected_normal = view_normal - axis * dot(view_normal, axis);
    const float cos_normal = saturate(dot(projected_normal, view_vector) / length(projected_normal));
    const float normal_angle = sign(dot(ortho_direction, projected_normal)) * acos(cos_normal);

    uint occluded_sectors = 0u;
    [unroll]
    for (uint step_index = 0u; step_index < GTVBAO_STEPS_PER_SIDE; ++step_index) {
      // XeGTAO's R1 sequence per step and its sample distribution.
      const float step_noise = frac(noise.y + float(slice + step_index * GTVBAO_STEPS_PER_SIDE) * 0.6180339887498948482f);
      const float step_distance = pow((float(step_index) + step_noise) / float(GTVBAO_STEPS_PER_SIDE), XE_GTAO_DEFAULT_SAMPLE_DISTRIBUTION_POWER) + min_step;
      const float2 pixel_offset = step_distance * screen_direction;
      const float mip = clamp(log2(length(pixel_offset)) - consts.DepthMIPSamplingOffset, 0.f, float(XE_GTAO_DEPTH_MIP_LEVELS - 1u));
      // Snap to the texel center as XeGTAO does, since the sample uses that texel's depth.
      const int2 snapped_offset = int2(round(pixel_offset));
      // Side 0 steps along the slice direction, at positive angles from the view vector. Side 1 steps against it.
      [unroll]
      for (uint side_index = 0u; side_index < 2u; ++side_index) {
        const int2 sample_pixel = int2(pixel) + (side_index == 0u ? snapped_offset : -snapped_offset);
        // There is no depth for a sample outside the screen, so it occludes nothing.
        if (any(uint2(sample_pixel) >= uint2(consts.ViewportSize))) continue;
        const float side_sign = (side_index == 0u ? 1.f : -1.f);
        const float2 sample_screen_position = (float2(sample_pixel) + 0.5f) * consts.ViewportPixelSize;
        // Mip m contains floor(size / 2^m) blocks of 2^m pixels, starting at the top left. Normalized coordinates drift
        // off those blocks when the size is not a multiple of 2^m, so address them directly.
        // Use the nearest mip, as point mip filtering selects it, or a finer one for a partial block at the right or
        // bottom edge.
        uint level = uint(mip + 0.5f);
        [loop]
        while (level > 0u && any((sample_pixel >> level) >= (int2(consts.ViewportSize) >> level))) --level;
        const float sample_z = view_depth.Load(int3(sample_pixel >> level, level));
        const float3 front_position = XeGTAO_ComputeViewspacePosition(sample_screen_position, sample_z, consts);
        // A point on or below the tangent plane occludes nothing. After the snap, a point of the same flat surface can
        // be off the slice, and would otherwise measure above the hemisphere's edge and set sectors.
        if (dot(front_position - center_position, view_normal) <= 0.f) continue;
        const float3 back_position = front_position - thickness * view_vector;
        // Use exact angles, since XeGTAO_FastACos's error alone sets sectors on a flat surface. Clamp because rounding
        // can push a normalized dot product past 1.
        const float front_angle = side_sign * acos(clamp(dot(normalize(front_position - center_position), view_vector), -1.f, 1.f));
        const float back_angle = side_sign * acos(clamp(dot(normalize(back_position - center_position), view_vector), -1.f, 1.f));
        occluded_sectors |= OccludedSectors(front_angle, back_angle, normal_angle);
      }
    }
    visibility += 1.f - float(countbits(occluded_sectors)) / float(GTVBAO_SECTOR_COUNT);
  }
  XeGTAO_OutputWorkingTerm(pixel, saturate(visibility / float(GTVBAO_SLICE_COUNT)), 0.f, occlusion_term_output);
}
