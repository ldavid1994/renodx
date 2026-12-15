// Draws skinned mesh triangles from the streamed-out clip positions of this frame and the previous one, with the camera
// jitter of each taken out. b1 / b11: the game view buffer, as this frame and the previous one left it; b12: the jitter
// of each frame.

#include "./upscaling_motion.hlsli"

MotionVertex main(float4 current_clip: CURRENT, float4 previous_clip: PREVIOUS) {
  return MakeMotionVertex(current_clip, previous_clip);
}
