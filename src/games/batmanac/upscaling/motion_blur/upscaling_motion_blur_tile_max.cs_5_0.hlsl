// First motion blur pass. Finds the longest blur half-vector in each screen tile, with one thread group per tile.

#include "./upscaling_motion_blur.hlsli"

RWTexture2D<float2> tile_max_output : register(u0);

// Each thread's longest half-vector (xy) and its squared length (z).
groupshared float3 longest_vectors[64];

[numthreads(8, 8, 1)]
void main(uint3 group_id: SV_GroupID, uint3 group_thread_id: SV_GroupThreadID, uint group_index: SV_GroupIndex) {
  uint width, height;
  motion_vector_texture.GetDimensions(width, height);
  const float2 screen_size = float2(width, height);
  const uint tile_size = uint(motion_blur_tile_size);
  const uint2 tile_origin = group_id.xy * tile_size;
  const uint2 tile_end = min(tile_origin + tile_size, uint2(width, height));

  float3 longest = 0.f;
  for (uint y = tile_origin.y + group_thread_id.y; y < tile_end.y; y += 8u) {
    for (uint x = tile_origin.x + group_thread_id.x; x < tile_end.x; x += 8u) {
      const float2 half_vector = BlurHalfVector(int2(x, y), screen_size);
      const float squared_length = dot(half_vector, half_vector);
      longest = (squared_length > longest.z ? float3(half_vector, squared_length) : longest);
    }
  }
  longest_vectors[group_index] = longest;
  GroupMemoryBarrierWithGroupSync();
  [unroll]
  for (uint stride = 32u; stride > 0u; stride >>= 1u) {
    // HLSL's && does not short-circuit. The bounds test needs a separate branch, or lanes past the stride would read
    // past the array.
    [branch]
    if (group_index < stride) {
      if (longest_vectors[group_index + stride].z > longest_vectors[group_index].z) {
        longest_vectors[group_index] = longest_vectors[group_index + stride];
      }
    }
    GroupMemoryBarrierWithGroupSync();
  }
  if (group_index == 0u) {
    tile_max_output[group_id.xy] = longest_vectors[0].xy;
  }
}
