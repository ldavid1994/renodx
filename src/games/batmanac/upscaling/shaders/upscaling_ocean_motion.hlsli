// Shared by the Ocean motion vertex shaders. Evaluates the position from the game's Waves or Skirt vertex shader twice:
// with this render's buffers, and with last render's buffers at the grid point that held the same world point then.
// b0 and b1 are the game's buffers at the draw. b2 and b11 are last render's copies. b3 is the map from this render's
// grid to last render's.

#include "./upscaling_motion.hlsli"

cbuffer ocean_constants : register(b0) {
  float4 ocean[29];
};

cbuffer previous_ocean_constants : register(b2) {
  float4 previous_ocean[29];
};

cbuffer ocean_grid : register(b3) {
  // Last render's PreViewTranslation minus this render's.
  float3 translation_change;
  // Slope of the rim fade over the grid: point count / ((point count - 4) * side length / 2).
  float rim_scale;
  // Columns of the inverse of last render's LocalToWorld rows 0-2. They convert a point relative to last render's row 3
  // to its grid x and y.
  float3 previous_grid_x;
  float3 previous_grid_y;
};

// The vertex's translated world position before the waves: LocalToWorld rows 0, 1 and 3 (b0 rows 11, 12 and 14) applied
// to the grid point.
float4 GridWorld(float4 constants[29], float2 grid) {
  return grid.y * constants[12] + constants[11] * grid.x + constants[14];
}

float4 Clip(float4 view_projection[4], float4 world) {
  return world.y * view_projection[1] + view_projection[0] * world.x + view_projection[2] * world.z + view_projection[3] * world.w;
}

// Returns the grid point that held this render's world point in last render.
float2 PreviousGrid(float4 world) {
  const float3 local = world.xyz + translation_change - previous_ocean[14].xyz;
  return float2(dot(local, previous_grid_x), dot(local, previous_grid_y));
}
