// Shared by the Ocean motion vertex shaders: the game Waves or Skirt vertex shader position, evaluated on the buffers
// of this render and of last render at the grid point that held the same world point then. b0 / b1: the game buffers at
// the draw; b2 / b11: copies from last render; b3: the map from the grid of this render to that of last render.

#include "./upscaling_motion.hlsli"

cbuffer ocean_constants : register(b0) {
  float4 ocean[29];
};

cbuffer previous_ocean_constants : register(b2) {
  float4 previous_ocean[29];
};

cbuffer ocean_grid : register(b3) {
  // PreViewTranslation of last render minus that of this render.
  float3 translation_change;
  // The rim fade slope over the grid: point count / ((point count - 4) * side length / 2).
  float rim_scale;
  // Columns of the inverse of the last-render LocalToWorld rows 0-2: a point relative to row 3 of that matrix to its
  // grid x and y.
  float3 previous_grid_x;
  float3 previous_grid_y;
};

// The vertex world position before the waves, translated: LocalToWorld rows 0, 1 and 3 (b0 rows 11, 12 and 14) on the
// grid point.
float4 GridWorld(float4 constants[29], float2 grid) {
  return grid.y * constants[12] + constants[11] * grid.x + constants[14];
}

float4 Clip(float4 view_projection[4], float4 world) {
  return world.y * view_projection[1] + view_projection[0] * world.x + view_projection[2] * world.z + view_projection[3] * world.w;
}

// The grid point that held the world point of this render in last render.
float2 PreviousGrid(float4 world) {
  const float3 local = world.xyz + translation_change - previous_ocean[14].xyz;
  return float2(dot(local, previous_grid_x), dot(local, previous_grid_y));
}
