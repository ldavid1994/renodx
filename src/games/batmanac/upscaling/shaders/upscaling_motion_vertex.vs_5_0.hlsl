// Draws a skinned mesh's triangles from its streamed-out clip positions of this frame and the previous one, with each
// frame's camera jitter removed.
// b1 and b11 are the game's view buffer as this frame and the previous one left it. b12 is each frame's jitter.

#include "./upscaling_motion.hlsli"

MotionVertex main(float4 current_clip: CURRENT, float4 previous_clip: PREVIOUS) {
  return MakeMotionVertex(current_clip, previous_clip);
}
