// Bokeh depth of field, tile dilation along DILATION_AXIS: each tile takes the largest and the smallest near and far
// radius of the tiles whose blur reaches it.

#include "./bokeh_dof.hlsli"

// The gathers' samples are blurred themselves, so a disc fades out past its radius. This covers the faded rim.
#define DILATION_REACH 1.5f
// Most tiles to search on each side, more than any slider position needs. A typed-in value can be far larger.
#define MAX_TILE_REACH 16

Texture2D<float4> source_radii : register(t0);
RWTexture2D<float4> dilated_radii : register(u0);

[numthreads(8, 8, 1)]
void main(uint3 id: SV_DispatchThreadID) {
  uint2 tile_count;
  source_radii.GetDimensions(tile_count.x, tile_count.y);
  if (any(id.xy >= tile_count)) return;

  float4 radii = source_radii[id.xy];
  // The tiles cover at least the scene's height.
  const int tile_reach = (int)min(ceil(BokehMaxRadius(tile_count.y * BOKEH_TILE_SIZE) * DILATION_REACH / BOKEH_TILE_SIZE), MAX_TILE_REACH);
  [loop]
  for (int offset = -tile_reach; offset <= tile_reach; ++offset) {
    if (offset == 0) continue;
    // Outside the texture, the load returns 0.
    const float4 other = source_radii.Load(int3(int2(id.xy) + DILATION_AXIS * offset, 0));
    const float2 size = abs(other.xy);
    const bool2 reaches = size > BOKEH_SHARP_RADIUS && size * DILATION_REACH > (abs(offset) - 1) * BOKEH_TILE_SIZE;
    radii.xz = reaches.x ? min(radii.xz, other.xz) : radii.xz;
    radii.yw = reaches.y ? float2(max(radii.y, other.y), min(radii.w, other.w)) : radii.yw;
  }
  dilated_radii[id.xy] = radii;
}
