// What the motion blur passes read of the upscaler's inputs: each pixel's blur half-vector and its view distance.

#include "../shaders/upscaling_common.hlsli"

// The motion handed to the upscaler: pixels from this frame's position to the previous frame's, x right, y down.
Texture2D<float2> motion_vector_texture : register(t1);
// The depth handed to the upscaler: device depth / P[2][2], 1 at infinity; the depth each pixel's motion was computed at.
Texture2D<float> upscaler_depth_texture : register(t2);

// The blur half-vector in pixels: the motion over half the shutter of a 30 fps frame, at most the tile size long. Object
// Only keeps the on-screen motion's direction and shortens it to the motion without the camera's at the same depth (the
// camera term rounded to half as the motion texture stores it): a static surface and a character the camera follows
// both stay sharp. A remainder under a quarter pixel is that rounding.
float2 BlurHalfVector(int2 pixel, float2 screen_size) {
  float2 motion = motion_vector_texture.Load(int3(pixel, 0));
  if (CUSTOM_MOTION_BLUR == CUSTOM_MOTION_BLUR_OBJECT_ONLY) {
    const float infinite_depth = 1.f - projection_terms.z;
    // The same expression as the upscaler's input pass, for the same rounding.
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

// The view distance of a depth handed to the upscaler; the sky's (1) and anything nearer than a millionth of the inverse
// distance stay at a million units.
float ViewDistance(float upscaler_depth) {
  const float infinite_depth = 1.f - projection_terms.z;
  return 1.f / max((upscaler_depth * infinite_depth - infinite_depth) * projection_terms.w, 1e-6f);
}
