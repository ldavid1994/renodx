// Second motion blur pass. Finds the longest half-vector among each tile and those of its eight neighbors whose blur
// reaches into it (Jimenez 2014).
// A fast silhouette therefore blurs over the static tiles it streaks across. An object moving beside a tile, but not
// into it, does not change that tile's direction.

Texture2D<float2> tile_max_texture : register(t0);
RWTexture2D<float2> neighbor_max_output : register(u0);

[numthreads(8, 8, 1)]
void main(uint3 dispatch_thread_id: SV_DispatchThreadID) {
  uint tiles_x, tiles_y;
  tile_max_texture.GetDimensions(tiles_x, tiles_y);
  if (dispatch_thread_id.x >= tiles_x || dispatch_thread_id.y >= tiles_y) return;

  const int2 tile = int2(dispatch_thread_id.xy);
  float2 longest = 0.f;
  float longest_squared = 0.f;
  for (int y = -1; y <= 1; ++y) {
    for (int x = -1; x <= 1; ++x) {
      const int2 offset = int2(x, y);
      const int2 neighbor_tile = tile + offset;
      if (any(uint2(neighbor_tile) >= uint2(tiles_x, tiles_y))) continue;
      const float2 neighbor = tile_max_texture.Load(int3(neighbor_tile, 0));
      // The blur extends both ways along the half-vector. A side neighbor reaches this tile with half a pixel or more
      // along that axis. A corner neighbor needs half a pixel or more along both axes, on the diagonal towards this
      // tile (x and y moving the same way relative to the offset).
      const bool2 axis = (offset != 0);
      const bool reaches = all(!axis || abs(neighbor) >= 0.5f) && (!all(axis) || neighbor.x * neighbor.y * float(offset.x * offset.y) > 0.f);
      const float squared_length = dot(neighbor, neighbor);
      if (reaches && squared_length > longest_squared) {
        longest = neighbor;
        longest_squared = squared_length;
      }
    }
  }
  neighbor_max_output[tile] = longest;
}
