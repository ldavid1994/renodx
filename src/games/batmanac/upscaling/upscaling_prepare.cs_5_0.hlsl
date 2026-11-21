// The upscaler's inputs from the jittered scene: color, device depth, motion in pixels (current to previous), and the mask that
// biases DLSS toward the current frame. Static surfaces get the camera's motion; characters get their own motion where
// it was captured, else the camera's motion and full bias.

#include "./upscaling_common.hlsli"

// 1 where a skinned mesh (characters, the cape) is the visible surface.
Texture2D<float> character_mask_texture : register(t1);
// Skinned draws: previous minus current NDC; CHARACTER_MOTION_UNKNOWN where none was captured.
Texture2D<float2> character_motion_texture : register(t2);
// Device depth of the moving draws in the end-of-frame batch, 0 elsewhere: their materials write other data into the
// scene alpha.
Texture2D<float> character_depth_texture : register(t3);
// The scene alpha accumulated up to the previous frame, at unjittered pixel centers.
Texture2D<float> depth_history_texture : register(t4);
// The previous frame's color input, for the warp error view; bound only in builds with the debug views.
Texture2D<float3> color_history_texture : register(t5);
RWTexture2D<float> depth_output : register(u0);
RWTexture2D<float2> motion_vector_output : register(u1);
RWTexture2D<float> bias_mask_output : register(u2);
RWTexture2D<float4> color_output : register(u3);
// Replaces the finished frame while a debug view is selected: HDR10 (PQ, BT.2020), as the swap chain.
RWTexture2D<float4> debug_output : register(u4);
RWTexture2D<float> depth_history_output : register(u5);
// Writes to it are dropped where it is unbound.
RWTexture2D<float4> color_history_output : register(u6);

// Debug views: hue is the direction, brightness the length (full at full_length pixels).
float3 MotionColor(float2 pixels, float full_length) {
  const float angle = atan2(pixels.y, pixels.x) / (2.f * 3.14159265f) + 0.5f;
  const float3 hue = saturate(abs(frac(angle + float3(0.f, 2.f / 3.f, 1.f / 3.f)) * 6.f - 3.f) - 1.f);
  return hue * saturate(length(pixels) / full_length);
}

[numthreads(8, 8, 1)]
void main(uint3 dispatch_thread_id: SV_DispatchThreadID) {
  uint width, height;
  scene_texture.GetDimensions(width, height);
  if (dispatch_thread_id.x >= width || dispatch_thread_id.y >= height) return;

  const int2 pixel = int2(dispatch_thread_id.xy);
  const float2 screen_size = float2(width, height);
  const float2 uv = (float2(pixel) + 0.5f) / screen_size;
  const float4 scene = scene_texture.Load(int3(pixel, 0));
  const bool is_character = character_mask_valid != 0.f && character_mask_texture.Load(int3(pixel, 0)) > 0.5f;

  // DLSS turns non-finite or negative input into black blotches around very bright effects.
  const float3 scene_color = (isfinite(scene.rgb) ? max(0.f, scene.rgb) : 0.f);
  color_output[pixel] = float4(scene_color, 1.f);
  color_history_output[pixel] = float4(scene_color, 1.f);

  // Moving draws' own motion and device depth.
  const float2 character_ndc_motion = character_motion_texture.Load(int3(pixel, 0));
  const float character_depth = character_depth_texture.Load(int3(pixel, 0));

  // 1 - device depth, as the scene alpha stores it: from the motion pass where a skinned draw wrote its depth.
  const float surface_alpha = (character_depth > 0.f ? 1.f - character_depth : scene.a);
  // Device depth reaches P[2][2] at infinity; divided by it, infinity is 1 as DLSS and FSR expect.
  depth_output[pixel] = (1.f - surface_alpha) / (1.f - projection_terms.z);

  // The jitter moved the image by jitter_pixels: this pixel's depth belongs to the ray at unjittered_uv, and DLSS and FSR
  // take motion without the jitter.
  const float2 unjittered_uv = uv - jitter_pixels / screen_size;
  const float2 ndc = float2(unjittered_uv.x * 2.f - 1.f, 1.f - unjittered_uv.y * 2.f);
  // The view point is homogeneous, (x, y, 1, 1 / view distance): distant surfaces keep their precision, and the sky
  // becomes a point at infinity.
  const float4 view_point = float4(ndc * projection_terms.xy, 1.f, (projection_terms.z - surface_alpha) * projection_terms.w);
  const float4 previous_clip = mul(view_point, view_to_previous_clip);
  const float2 previous_uv = float2(previous_clip.x, -previous_clip.y) / previous_clip.w * 0.5f + 0.5f;
  // A point behind the previous camera has no previous position on screen.
  float2 camera_motion = (previous_uv - unjittered_uv) * screen_size;
  const bool camera_reprojected = previous_clip.w > 0.f && all(isfinite(camera_motion));
  if (!camera_reprojected) {
    camera_motion = 0.f;
  }
  float2 motion = camera_motion;
  bool has_character_motion = false;
  if (is_character) {
    has_character_motion = abs(character_ndc_motion.x) < CHARACTER_MOTION_UNKNOWN * 0.5f;
    // NDC y points up; the motion pass already took each frame's jitter out. Without captured motion the camera's
    // motion (as if static) is closer than none.
    motion = (has_character_motion ? character_ndc_motion * float2(0.5f, -0.5f) * screen_size : camera_motion);
  }
  motion_vector_output[pixel] = (CUSTOM_DLAA_DEBUG_VIEW == CUSTOM_DLAA_DEBUG_VIEW_UPSCALER_TRACKED_MOTION ? motion - camera_motion : motion);
  bias_mask_output[pixel] = ((is_character && !has_character_motion) ? 1.f : 0.f);

  // The later passes read depth from the scene alpha, where an edge pixel switches between near and far with the jitter;
  // accumulated along the motion and kept within this frame's 3x3 range, it holds their average.
  float neighborhood_min = scene.a;
  float neighborhood_max = scene.a;
  for (int y = -1; y <= 1; ++y) {
    for (int x = -1; x <= 1; ++x) {
      const float neighbor = scene_texture.Load(int3(clamp(pixel + int2(x, y), 0, int2(width, height) - 1), 0)).a;
      neighborhood_min = min(neighborhood_min, neighbor);
      neighborhood_max = max(neighborhood_max, neighbor);
    }
  }
  // Filtered at the fractional position, so sub-pixel motion moves the history too.
  const float2 history_position = float2(pixel) + motion;
  float accumulated_alpha = scene.a;
  if (depth_history_valid != 0.f && (has_character_motion || camera_reprojected) && all(history_position >= -0.5f)
      && all(history_position <= screen_size - 0.5f)) {
    const float2 sample_pixel = clamp(history_position, 0.f, screen_size - 1.f);
    const int2 base = int2(floor(sample_pixel));
    const float2 weight = sample_pixel - float2(base);
    const int2 last_pixel = int2(width, height) - 1;
    const float filtered_history =
        lerp(lerp(depth_history_texture.Load(int3(base, 0)), depth_history_texture.Load(int3(min(base + int2(1, 0), last_pixel), 0)), weight.x),
             lerp(depth_history_texture.Load(int3(min(base + int2(0, 1), last_pixel), 0)), depth_history_texture.Load(int3(min(base + 1, last_pixel), 0)), weight.x),
             weight.y);
    accumulated_alpha = lerp(clamp(filtered_history, neighborhood_min, neighborhood_max), scene.a, 0.1f);
  }
  depth_history_output[pixel] = accumulated_alpha;
  if (CUSTOM_DLAA_DEBUG_VIEW == 0.f || CUSTOM_DLAA_DEBUG_VIEW == CUSTOM_DLAA_DEBUG_VIEW_UPSCALER_TRACKED_MOTION) return;

  const float3 dimmed_scene = scene_color * 0.1f;
  // The motion as DLSS and FSR read it from the half-precision motion texture.
  const float2 handed_motion = f16tof32(f32tof16(motion));
  float3 output_color = dimmed_scene;
  if (CUSTOM_DLAA_DEBUG_VIEW == 1.f) {
    // Motion handed to DLSS, full at 16 pixels.
    output_color = lerp(dimmed_scene, MotionColor(motion, 1.f), saturate(length(motion) / 16.f));
  } else if (CUSTOM_DLAA_DEBUG_VIEW == 2.f) {
    // Characters' own motion against the camera's, full at 4 pixels: black when they stand still; red without motion.
    if (has_character_motion) {
      output_color = MotionColor(motion - camera_motion, 4.f);
    } else if (is_character) {
      output_color = float3(1.f, 0.f, 0.f);
    }
  } else if (CUSTOM_DLAA_DEBUG_VIEW == 3.f) {
    // The motion handed to DLSS in pixels: red x, green y; negative axes show black.
    output_color = float3(max(handed_motion, 0.f), 0.f);
  } else if (CUSTOM_DLAA_DEBUG_VIEW == 4.f && depth_history_valid != 0.f) {
    // The previous input where the motion says this pixel's surface was (each image shifted by its own jitter) against this
    // frame's: black where the motion is right; blue off screen, which spans texel indices [-0.5, size - 0.5].
    const float2 previous_pixel = float2(pixel) + handed_motion - jitter_pixels + previous_jitter_pixels;
    if (all(previous_pixel >= -0.5f) && all(previous_pixel <= screen_size - 0.5f)) {
      const float2 sample_pixel = clamp(previous_pixel, 0.f, screen_size - 1.f);
      const int2 base = int2(floor(sample_pixel));
      const float2 weight = sample_pixel - float2(base);
      const int2 last_pixel = int2(width, height) - 1;
      const float3 previous_color =
          lerp(lerp(color_history_texture.Load(int3(base, 0)), color_history_texture.Load(int3(min(base + int2(1, 0), last_pixel), 0)), weight.x),
               lerp(color_history_texture.Load(int3(min(base + int2(0, 1), last_pixel), 0)), color_history_texture.Load(int3(min(base + 1, last_pixel), 0)), weight.x),
               weight.y);
      output_color = abs(previous_color / (1.f + previous_color) - scene_color / (1.f + scene_color)) * 4.f;
    } else {
      output_color = float3(0.f, 0.f, 0.25f);
    }
  } else if (CUSTOM_DLAA_DEBUG_VIEW == 5.f) {
    // The motion handed to DLSS without the camera's, in pixels: red |x|, green |y|; black on static and untracked surfaces.
    output_color = float3(abs(motion - camera_motion), 0.f);
  } else if (CUSTOM_DLAA_DEBUG_VIEW == 6.f) {
    // Red wherever the motion differs from the camera's: the surfaces with motion of their own.
    output_color = float3((any(motion != camera_motion) ? 1.f : 0.f), 0.f, 0.f);
  }
  // 1 is Graphics White, as the HUD's white.
  debug_output[pixel] = float4(renodx::color::pq::EncodeSafe(renodx::color::bt2020::from::BT709(output_color), RENODX_GRAPHICS_WHITE_NITS), 1.f);
}
