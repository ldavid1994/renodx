// The motion blur's second pass: the longest tile half-vector among each tile and its eight neighbors, so that a fast
// silhouette blurs out over the static tiles beside it.

Texture2D<float2> tile_max_texture : register(t0);
RWTexture2D<float2> neighbor_max_output : register(u0);

[numthreads(8, 8, 1)]
void main(uint3 dispatch_thread_id: SV_DispatchThreadID) {
  uint tiles_x, tiles_y;
  tile_max_texture.GetDimensions(tiles_x, tiles_y);
  if (dispatch_thread_id.x >= tiles_x || dispatch_thread_id.y >= tiles_y) return;

  const int2 tile = int2(dispatch_thread_id.xy);
  const int2 last_tile = int2(tiles_x, tiles_y) - 1;
  float2 longest = 0.f;
  float longest_squared = 0.f;
  for (int y = -1; y <= 1; ++y) {
    for (int x = -1; x <= 1; ++x) {
      const float2 neighbor = tile_max_texture.Load(int3(clamp(tile + int2(x, y), 0, last_tile), 0));
      const float squared_length = dot(neighbor, neighbor);
      if (squared_length > longest_squared) {
        longest = neighbor;
        longest_squared = squared_length;
      }
    }
  }
  neighbor_max_output[tile] = longest;
}
