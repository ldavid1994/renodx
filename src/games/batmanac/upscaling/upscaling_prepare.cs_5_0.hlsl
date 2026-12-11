// The upscaler's inputs from the jittered scene: color, device depth, motion in pixels (current to previous), and the masks
// that favor the current frame. Static surfaces and the museum glass in front of them get the camera's motion; characters
// get their own motion where it was captured, else the camera's motion and the bias or reactive mask; effects get DLSS's
// bias by their share of the light, FSR's transparency & composition mask by AMD's automatic-mask test.

#include "./upscaling_common.hlsli"

// 1 where a skinned mesh (characters, the cape) is the visible surface.
Texture2D<float> character_mask_texture : register(t1);
// Skinned draws: previous minus current NDC; CHARACTER_MOTION_UNKNOWN where none was captured.
Texture2D<float2> character_motion_texture : register(t2);
// Device depth of the moving draws, read where the mask marks one (elsewhere a hidden draw's may remain): the Ocean writes
// none into the scene depth.
Texture2D<float> character_depth_texture : register(t3);
// The scene alpha accumulated up to the previous frame, at unjittered pixel centers, and how many frames it averages.
Texture2D<float2> depth_history_texture : register(t4);
// The previous frame's color input, for the warp error view; bound only in builds with the debug views.
Texture2D<float3> color_history_texture : register(t5);
// The color the listed effects add to the scene this frame; unbound (0) in a frame without them.
Texture2D<float3> effect_color_texture : register(t6);
// The scene's device depth as the base passes wrote it, at the scene's jitter; 1 where nothing was drawn.
Texture2D<float> scene_depth_texture : register(t7);
// The device depth of the nearest museum glass pane, 1 where none drew; read only while glass_depth_valid is set.
Texture2D<float> glass_depth_texture : register(t8);
RWTexture2D<float> depth_output : register(u0);
RWTexture2D<float2> motion_vector_output : register(u1);
RWTexture2D<float> bias_mask_output : register(u2);
RWTexture2D<float4> color_output : register(u3);
// Replaces the finished frame while a debug view is selected: HDR10 (PQ, BT.2020), as the swap chain.
RWTexture2D<float4> debug_output : register(u4);
RWTexture2D<float2> depth_history_output : register(u5);
// Writes to it are dropped where it is unbound.
RWTexture2D<float4> color_history_output : register(u6);
// Written only for FSR.
RWTexture2D<float> transparency_composition_output : register(u7);

// Debug views: hue is the direction, brightness the length (full at full_length pixels).
float3 MotionColor(float2 pixels, float full_length) {
  const float angle = atan2(pixels.y, pixels.x) / (2.f * 3.14159265f) + 0.5f;
  const float3 hue = saturate(abs(frac(angle + float3(0.f, 2.f / 3.f, 1.f / 3.f)) * 6.f - 3.f) - 1.f);
  return hue * saturate(length(pixels) / full_length);
}

// FSR's own tone map for its automatic masks.
float3 FsrTonemap(float3 color) {
  return color / (max(max(0.f, color.r), max(color.g, color.b)) + 1.f);
}

// The camera's motion in pixels of a still point on the unjittered ray of uv at the given device depth. The view point is
// homogeneous, (x, y, 1, 1 / view distance): distant surfaces keep their precision, and the sky becomes a point at
// infinity. A point behind the previous camera has no previous position on screen: no motion, not reprojected.
float2 CameraMotion(float2 unjittered_uv, float device_depth, float infinite_depth, float2 screen_size, out bool reprojected) {
  const float2 ndc = float2(unjittered_uv.x * 2.f - 1.f, 1.f - unjittered_uv.y * 2.f);
  const float4 view_point = float4(ndc * projection_terms.xy, 1.f, (device_depth - infinite_depth) * projection_terms.w);
  const float4 previous_clip = mul(view_point, view_to_previous_clip);
  const float2 previous_uv = float2(previous_clip.x, -previous_clip.y) / previous_clip.w * 0.5f + 0.5f;
  const float2 motion = (previous_uv - unjittered_uv) * screen_size;
  reprojected = previous_clip.w > 0.f && all(isfinite(motion));
  return (reprojected ? motion : 0.f);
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
  const bool character_marked = character_mask_valid != 0.f && character_mask_texture.Load(int3(pixel, 0)) > 0.5f;

  // DLSS turns non-finite or negative input into black blotches around very bright effects.
  const float3 scene_color = (isfinite(scene.rgb) ? max(0.f, scene.rgb) : 0.f);
  color_output[pixel] = float4(scene_color, 1.f);
  color_history_output[pixel] = float4(scene_color, 1.f);

  // Moving draws' own motion and device depth.
  const float2 character_ndc_motion = character_motion_texture.Load(int3(pixel, 0));
  const float character_depth = character_depth_texture.Load(int3(pixel, 0));

  // From the motion pass where the mask marks a moving draw, which writes its depth with the mask. A museum glass pane in
  // front of that surface (a smaller device depth) takes its place with the camera's motion; at equal depth the surface
  // keeps its own. Device depth reaches P[2][2] at infinity: the clear value beyond it stays at infinity, and divided by it,
  // infinity is 1 as DLSS and FSR expect.
  const float infinite_depth = 1.f - projection_terms.z;
  const float surface_depth = (character_marked ? character_depth : scene_depth_texture.Load(int3(pixel, 0)));
  const float glass_depth = (glass_depth_valid != 0.f ? glass_depth_texture.Load(int3(pixel, 0)) : 1.f);
  const bool glass_in_front = glass_depth < surface_depth;
  const bool is_character = character_marked && !glass_in_front;
  const float device_depth = min((glass_in_front ? glass_depth : surface_depth), infinite_depth);
  depth_output[pixel] = device_depth / infinite_depth;

  // The jitter moved the image by jitter_pixels: this pixel's depth belongs to the ray at unjittered_uv, and DLSS and FSR
  // take motion without the jitter.
  const float2 unjittered_uv = uv - jitter_pixels / screen_size;
  bool camera_reprojected = false;
  const float2 camera_motion = CameraMotion(unjittered_uv, device_depth, infinite_depth, screen_size, camera_reprojected);
  float2 motion = camera_motion;
  bool has_character_motion = false;
  if (is_character) {
    has_character_motion = abs(character_ndc_motion.x) < CHARACTER_MOTION_UNKNOWN * 0.5f;
    // NDC y points up; the motion pass already took each frame's jitter out. Without captured motion the camera's
    // motion (as if static) is closer than none.
    motion = (has_character_motion ? character_ndc_motion * float2(0.5f, -0.5f) * screen_size : camera_motion);
  }
  motion_vector_output[pixel] = (CUSTOM_DLAA_DEBUG_VIEW == CUSTOM_DLAA_DEBUG_VIEW_UPSCALER_TRACKED_MOTION ? motion - camera_motion : motion);
  // Effects carry the motion of the surface behind them, and characters without captured motion the camera's: the upscaler
  // favors the current frame there.
  const bool character_without_motion = is_character && !has_character_motion;
  const float3 effect_color = max(0.f, effect_color_texture.Load(int3(pixel, 0)));
  if (fsr_masks != 0.f) {
    // AMD's recommended values: reactive at most 0.9; the transparency & composition mask as AMD's automatic mask with the
    // values of its sample (scale 1, 0.9 where FSR's tone-mapped color changes by 0.2 in a channel).
    bias_mask_output[pixel] = (character_without_motion ? 0.9f : 0.f);
    const float3 effect_change = abs(FsrTonemap(scene_color) - FsrTonemap(max(0.f, scene_color - effect_color)));
    transparency_composition_output[pixel] = (max(effect_change.r, max(effect_change.g, effect_change.b)) >= 0.2f ? 0.9f : 0.f);
  } else {
    // By the effects' share of the pixel's light, full from half.
    const float effect_share = renodx::color::y::from::BT709(effect_color) / max(renodx::color::y::from::BT709(scene_color), 1e-4f);
    bias_mask_output[pixel] = max((character_without_motion ? 1.f : 0.f), saturate(effect_share * 2.f));
  }

  // The later passes read depth from the scene alpha, where an edge pixel switches between near and far with the jitter.
  // The history averages the frames of one jitter cycle with equal weights, then holds that average while it stays within
  // this frame's 3x3 range; leaving the range restarts the average from the range's edge.
  float neighborhood_min = scene.a;
  float neighborhood_max = scene.a;
  for (int y = -1; y <= 1; ++y) {
    for (int x = -1; x <= 1; ++x) {
      const float neighbor = scene_texture.Load(int3(clamp(pixel + int2(x, y), 0, int2(width, height) - 1), 0)).a;
      neighborhood_min = min(neighborhood_min, neighbor);
      neighborhood_max = max(neighborhood_max, neighbor);
    }
  }
  // The scene alpha behind a museum glass pane is the surface's: its history follows that surface's motion.
  float2 history_motion = motion;
  bool history_reprojected = has_character_motion || camera_reprojected;
  if (glass_in_front) {
    history_motion = CameraMotion(unjittered_uv, min(surface_depth, infinite_depth), infinite_depth, screen_size, history_reprojected);
    if (character_marked && abs(character_ndc_motion.x) < CHARACTER_MOTION_UNKNOWN * 0.5f) {
      history_motion = character_ndc_motion * float2(0.5f, -0.5f) * screen_size;
      history_reprojected = true;
    }
  }
  // Filtered at the fractional position, so sub-pixel motion moves the history too.
  const float2 history_position = float2(pixel) + history_motion;
  // A frame without a jitter sample restarts the average: its alpha is not one of the cycle's phases.
  float accumulated_alpha = scene.a;
  float accumulated_frames = jitter_sampled;
  if (jitter_sampled != 0.f && depth_history_valid != 0.f && history_reprojected && all(history_position >= -0.5f)
      && all(history_position <= screen_size - 0.5f)) {
    const float2 sample_pixel = clamp(history_position, 0.f, screen_size - 1.f);
    const int2 base = int2(floor(sample_pixel));
    const float2 weight = sample_pixel - float2(base);
    const int2 last_pixel = int2(width, height) - 1;
    const float2 history_00 = depth_history_texture.Load(int3(base, 0));
    const float2 history_10 = depth_history_texture.Load(int3(min(base + int2(1, 0), last_pixel), 0));
    const float2 history_01 = depth_history_texture.Load(int3(min(base + int2(0, 1), last_pixel), 0));
    const float2 history_11 = depth_history_texture.Load(int3(min(base + 1, last_pixel), 0));
    const float filtered_history = lerp(lerp(history_00.x, history_10.x, weight.x), lerp(history_01.x, history_11.x, weight.x), weight.y);
    // The fewest frames among the taps that contribute: a tap that restarted makes the filtered value as new as it is.
    const float4 tap_weights = float4((1.f - weight.x) * (1.f - weight.y), weight.x * (1.f - weight.y), (1.f - weight.x) * weight.y, weight.x * weight.y);
    const float4 tap_frames = (tap_weights > 0.f ? float4(history_00.y, history_10.y, history_01.y, history_11.y) : jitter_phase_count);
    const float history_frames = min(min(tap_frames.x, tap_frames.y), min(tap_frames.z, tap_frames.w));
    const float clamped_history = clamp(filtered_history, neighborhood_min, neighborhood_max);
    const bool held = (clamped_history == filtered_history);
    // A clamped history counts as one frame, a history from a frame without a jitter sample as none.
    const float frames_before = (held ? history_frames : min(history_frames, 1.f));
    if (frames_before >= jitter_phase_count) {
      accumulated_alpha = clamped_history;
      accumulated_frames = jitter_phase_count;
    } else {
      accumulated_alpha = lerp(clamped_history, scene.a, 1.f / (frames_before + 1.f));
      accumulated_frames = frames_before + 1.f;
    }
  }
  depth_history_output[pixel] = float2(accumulated_alpha, accumulated_frames);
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
  } else if (CUSTOM_DLAA_DEBUG_VIEW == 8.f) {
    // The distance of the depth handed to the upscaler, white at 2^20 units on a log scale; blue at infinity.
    const float inverse_distance = (device_depth - infinite_depth) * projection_terms.w;
    output_color = (inverse_distance > 0.f ? saturate(log2(1.f / inverse_distance) / 20.f) : float3(0.f, 0.f, 0.25f));
  }
  // 1 is Graphics White, as the HUD's white.
  debug_output[pixel] = float4(renodx::color::pq::EncodeSafe(renodx::color::bt2020::from::BT709(output_color), RENODX_GRAPHICS_WHITE_NITS), 1.f);
}
