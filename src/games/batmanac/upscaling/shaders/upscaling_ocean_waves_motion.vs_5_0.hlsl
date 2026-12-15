// The Ocean Waves' motion. Evaluates the position from the stock Waves vertex shader at this render and at last render,
// for the grid point that held the same world point then. That point's rim fade is computed the same way as in the
// stock vertex buffer.

#include "./upscaling_ocean_motion.hlsli"

// Adds one wave's height and horizontal displacement, from its b0 rows: direction, frequencies and phases.
void AddWave(float4 ripple, float4 sample_position, float4 direction, float4 frequencies, float4 phases, inout float height, inout float2 horizontal) {
  const float4 phase = (ripple * 400.f + dot(direction.yx, sample_position.zw)) * frequencies + phases;
  height += dot(abs(frac(phase) - 0.5f), 0.5f);
  horizontal += dot(abs(frac(phase + 0.25f) * 2.f - 1.f) - 0.5f, frequencies) * direction.xy;
}

// Returns the displaced, translated world position of a grid point with its rim fade, computed like the stock shader.
float4 WavesWorld(float4 constants[29], float2 grid, float rim) {
  float4 world = GridWorld(constants, grid);
  // World point where the waves are sampled (with the camera position added back).
  const float4 sample_position = world.xyyx + constants[10].xyyx;
  const float2 scroll = constants[15].x * float2(0.05f, -0.05f);
  float4 ripple = sample_position.wwzz * float4(0.894f, 3.019f, 2.678f, 1.847f);
  ripple = sample_position.wzwz * float4(1.184f, 2.167f, 0.568f, 2.674f) + ripple;
  ripple = sample_position.zzww * float4(2.197f, 0.269f, 2.197f, 2.134f) + ripple;
  ripple = ripple * float4(0.0001f, 0.0003f, 0.0004f, 0.0005f) + scroll.xyyx;
  ripple = abs(frac(ripple) - 0.5f) - 0.25f;
  float height = 0.f;
  float2 horizontal = 0.f;
  // Sum the waves in the same order as the stock shader.
  AddWave(ripple, sample_position, constants[26], constants[18], constants[22], height, horizontal);
  AddWave(ripple, sample_position, constants[25], constants[17], constants[21], height, horizontal);
  AddWave(ripple, sample_position, constants[27], constants[19], constants[23], height, horizontal);
  AddWave(ripple, sample_position, constants[28], constants[20], constants[24], height, horizontal);
  height *= 0.25f;
  const float fade = saturate(saturate((length(world.xy) - 1000.f) * -0.00125f) + rim);
  const float amplitude = fade * constants[15].y;
  world.xy += amplitude * horizontal * constants[15].z;
  world.z += amplitude * (height * height * height * 4.f);
  return world;
}

MotionVertex main(float2 grid: POSITION0, float rim: COLOR0) {
  const float2 previous_grid = PreviousGrid(GridWorld(ocean, grid));
  const float previous_rim = saturate(2.f * (1.f - max(abs(previous_grid.x), abs(previous_grid.y)) * rim_scale));
  MotionVertex output;
  output.current_clip = Clip(view_projection_rows, WavesWorld(ocean, grid, rim));
  output.position = output.current_clip;
  output.previous_clip = Clip(previous_view_projection_rows, WavesWorld(previous_ocean, previous_grid, previous_rim));
  return output;
}
