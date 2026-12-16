#ifndef SRC_GAMES_BATMANAC_SHARED_H_
#define SRC_GAMES_BATMANAC_SHARED_H_

// Must be 32bit aligned
// Should be 4x32
struct ShaderInjectData {
  float peak_white_nits;
  float diffuse_white_nits;
  float graphics_white_nits;
  float color_grade_strength;
  float tone_map_type;
  float tone_map_exposure;
  float tone_map_highlights;
  float tone_map_shadows;
  float tone_map_contrast;
  float tone_map_saturation;
  float tone_map_highlight_definition;
  float tone_map_shadow_softness;
  float tone_map_deep_shadow;
  float tone_map_highlight_saturation;
  float tone_map_blowout;
  float gamma_correction;
  float custom_bloom;
  float custom_dof;
  float custom_dlaa_debug_view;
  float custom_motion_blur;
  float custom_motion_blur_strength;
  float custom_motion_blur_taps;
  float custom_ambient_occlusion;
  float custom_ambient_occlusion_quality;
  float custom_ambient_occlusion_strength;
  float custom_dof_mode;
  float custom_dof_samples;
  // Set by the add-on before each draw that reads it, not by a setting.
  float custom_dof_bokeh;
};

#define CUSTOM_TONE_MAP_TYPE_PRISM 4.f
// Debug view that passes the upscaler motion without the camera's motion, for the upscaler debug overlay.
#define CUSTOM_DLAA_DEBUG_VIEW_UPSCALER_TRACKED_MOTION 7.f
// Motion Blur setting that blurs only the motion of draws that move independently of the camera.
#define CUSTOM_MOTION_BLUR_OBJECT_ONLY 1.f
// Clear value of the character motion texture, where no motion was captured.
#define CHARACTER_MOTION_UNKNOWN 32768.f

#ifndef __cplusplus
#if ((__SHADER_TARGET_MAJOR == 5 && __SHADER_TARGET_MINOR >= 1) || __SHADER_TARGET_MAJOR >= 6)
cbuffer shader_injection : register(b13, space50) {
#elif (__SHADER_TARGET_MAJOR < 5) || ((__SHADER_TARGET_MAJOR == 5) && (__SHADER_TARGET_MINOR < 1))
cbuffer shader_injection : register(b13) {
#endif
  ShaderInjectData shader_injection : packoffset(c0);
}

#define RENODX_TONE_MAP_TYPE        shader_injection.tone_map_type
#define RENODX_PEAK_WHITE_NITS      shader_injection.peak_white_nits
#define RENODX_DIFFUSE_WHITE_NITS   shader_injection.diffuse_white_nits
#define RENODX_GRAPHICS_WHITE_NITS  shader_injection.graphics_white_nits
#define RENODX_GAMMA_CORRECTION     shader_injection.gamma_correction
#define RENODX_TONE_MAP_EXPOSURE    shader_injection.tone_map_exposure
#define RENODX_TONE_MAP_HIGHLIGHTS  shader_injection.tone_map_highlights
#define RENODX_TONE_MAP_SHADOWS     shader_injection.tone_map_shadows
#define RENODX_TONE_MAP_CONTRAST    shader_injection.tone_map_contrast
#define RENODX_TONE_MAP_SATURATION  shader_injection.tone_map_saturation
#define RENODX_COLOR_GRADE_STRENGTH shader_injection.color_grade_strength
#define CUSTOM_BLOOM                shader_injection.custom_bloom
#define CUSTOM_DOF                  shader_injection.custom_dof
#define CUSTOM_HIGHLIGHT_DEFINITION shader_injection.tone_map_highlight_definition
#define CUSTOM_SHADOW_SOFTNESS      shader_injection.tone_map_shadow_softness
#define CUSTOM_DEEP_SHADOW          shader_injection.tone_map_deep_shadow
#define CUSTOM_HIGHLIGHT_SATURATION shader_injection.tone_map_highlight_saturation
#define CUSTOM_BLOWOUT              shader_injection.tone_map_blowout
#define CUSTOM_DLAA_DEBUG_VIEW      shader_injection.custom_dlaa_debug_view
#define CUSTOM_MOTION_BLUR          shader_injection.custom_motion_blur
#define CUSTOM_MOTION_BLUR_STRENGTH shader_injection.custom_motion_blur_strength
#define CUSTOM_MOTION_BLUR_TAPS     shader_injection.custom_motion_blur_taps
#define CUSTOM_AMBIENT_OCCLUSION          shader_injection.custom_ambient_occlusion
#define CUSTOM_AMBIENT_OCCLUSION_QUALITY  shader_injection.custom_ambient_occlusion_quality
#define CUSTOM_AMBIENT_OCCLUSION_STRENGTH shader_injection.custom_ambient_occlusion_strength
// Samples around the center of each bokeh kernel (Quality): 36, 64 or 100.
#define CUSTOM_DOF_SAMPLES          shader_injection.custom_dof_samples
// Nonzero while the bokeh passes provide this draw's depth of field, instead of the stock blur.
#define CUSTOM_DOF_BOKEH            shader_injection.custom_dof_bokeh

// Disable the peak clamp in the tone map pass, since the swap chain proxy scales down colors whose largest channel
// exceeds Peak Brightness. The other values are draw.hlsl's defaults.
#define RENODX_TONE_MAP_CLAMP_PEAK             renodx::color::convert::COLOR_SPACE_NONE
#define RENODX_SWAP_CHAIN_CLAMP_COLOR_SPACE    renodx::color::convert::COLOR_SPACE_BT2020
#define RENODX_SWAP_CHAIN_ENCODING             renodx::draw::ENCODING_PQ
#define RENODX_SWAP_CHAIN_ENCODING_COLOR_SPACE renodx::color::convert::COLOR_SPACE_BT2020

#include "../../shaders/renodx.hlsl"

#endif

#endif  // SRC_GAMES_BATMANAC_SHARED_H_
