// The Ocean Skirt's motion. Evaluates the position from the game's Skirt vertex shader (no waves) at this render and at
// last render, for the grid point that held the same world point then.

#include "./upscaling_ocean_motion.hlsli"

MotionVertex main(float2 grid: POSITION0) {
  const float4 world = GridWorld(ocean, grid);
  MotionVertex output;
  output.current_clip = Clip(view_projection_rows, world);
  output.position = output.current_clip;
  output.previous_clip = Clip(previous_view_projection_rows, GridWorld(previous_ocean, PreviousGrid(world)));
  return output;
}
