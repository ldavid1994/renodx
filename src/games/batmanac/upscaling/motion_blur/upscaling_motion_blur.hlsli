// Derives what the motion blur passes need from the upscaler's inputs: each pixel's blur half-vector and view distance.

#include "../shaders/upscaling_common.hlsli"

// The motion passed to the upscaler, in pixels from this frame's position to the previous frame's (x right, y down).
Texture2D<float2> motion_vector_texture : register(t1);
// The depth passed to the upscaler, as device depth / P[2][2] (1 at infinity). Each pixel's motion was computed at this
// depth.
Texture2D<float> upscaler_depth_texture : register(t2);

// Returns the blur half-vector in pixels. It is the motion over half the shutter of a 30 fps frame, limited to the tile
// size.
// Object Only keeps the direction of the on-screen motion and shortens it to the length of the motion left after
// removing the camera's motion at the same depth. Static surfaces and a character that the camera follows both stay
// sharp.
// The camera term is rounded to half, as stored in the motion texture. A remainder under a quarter pixel is only that
// rounding.
float2 BlurHalfVector(int2 pixel, float2 screen_size) {
  float2 motion = motion_vector_texture.Load(int3(pixel, 0));
  if (CUSTOM_MOTION_BLUR == CUSTOM_MOTION_BLUR_OBJECT_ONLY) {
    const float infinite_depth = 1.f - projection_terms.z;
    // Use the same expression as the upscaler's input pass to get the same rounding.
    const float2 uv = (float2(pixel) + 0.5f) / screen_size;
    const float2 unjittered_uv = uv - jitter_pixels / screen_size;
    const float device_depth = upscaler_depth_texture.Load(int3(pixel, 0)) * infinite_depth;
    bool reprojected = false;
    const float2 camera_motion = CameraMotion(unjittered_uv, device_depth, infinite_depth, screen_size, reprojected);
    const float2 object_motion = motion - f16tof32(f32tof16(camera_motion));
    const float object_squared = dot(object_motion, object_motion);
    const float screen_squared = dot(motion, motion);
    if (!(object_squared >= 0.25f * 0.25f) || !(screen_squared > 0.f)) {
      motion = 0.f;
    } else if (object_squared < screen_squared) {
      motion *= sqrt(object_squared / screen_squared);
    }
  }
  const float2 half_vector = motion * (CUSTOM_MOTION_BLUR_STRENGTH * 0.5f * motion_blur_fps_scale);
  const float half_length = length(half_vector);
  if (!(half_length <= motion_blur_tile_size)) {
    return (isfinite(half_length) ? half_vector * (motion_blur_tile_size / half_length) : 0.f);
  }
  return half_vector;
}

// Returns the view distance of a depth passed to the upscaler. The inverse distance is clamped to at least one
// millionth, so the sky (1) and anything farther are at a million units.
float ViewDistance(float upscaler_depth) {
  const float infinite_depth = 1.f - projection_terms.z;
  return 1.f / max((upscaler_depth * infinite_depth - infinite_depth) * projection_terms.w, 1e-6f);
}
