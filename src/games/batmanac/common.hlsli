#ifndef SRC_GAMES_BATMANAC_COMMON_HLSLI_
#define SRC_GAMES_BATMANAC_COMMON_HLSLI_

#include "./shared.h"
#include "./prism.hlsl"

// Prism formation matrices from Jon's Prism Primary Tool: BT.709 reference, D65, red / green / blue reach 0.87 / 0.835
// / 0.9025 and hue offsets 2.85 / -2.85 / -2.2 degrees.
static const float3x3 PRISM_INSET = {
  0.837994375f, 0.121985708f, 0.040019924f,
  0.053515674f, 0.840078424f, 0.106405900f,
  0.027223711f, 0.062720803f, 0.910055471f
};
static const float3x3 PRISM_INSET_TO_XYZ = {
  0.465447028f, 0.347827434f, 0.137181465f,
  0.201971916f, 0.823916833f, -0.025888749f,
  -0.014885053f, 0.066597872f, 1.037344947f
};
static const float3x3 PRISM_OUTSET = {
  1.205413449f, -0.172584036f, -0.032829421f,
  -0.072857369f, 1.211279154f, -0.138421785f,
  -0.031037839f, -0.078318328f, 1.109356184f
};

// Emissive flame sheets have their cool (edge) color above SDR white but their hot (core) color at it, so the core
// looks darker once nothing clips.
// Outside Vanilla, scale a dimmer hot color by the cool color's luminance above white, keeping its hue. When the cool
// color is at or below white, both colors are unchanged.
float3 MatchHotLuminance(float3 cool_color, float3 hot_color) {
  if (RENODX_TONE_MAP_TYPE == renodx::draw::TONE_MAP_TYPE_VANILLA) return hot_color;
  const float cool_luminance = renodx::color::y::from::BT709(cool_color);
  const float hot_luminance = renodx::color::y::from::BT709(hot_color);
  if (hot_luminance <= 0.f) return hot_color;
  const float target_luminance = max(hot_luminance, cool_luminance - max(0.f, 1.f - hot_luminance));
  return hot_color * (target_luminance / hot_luminance);
}

// Green / red ratio (linear) of each flipbook fire texture just below its red ceiling. The torch and Exp-test4_16
// values are reduced, so that stacked torch layers keep their color and the explosion stays orange instead of salmon.
static const float EXPLOSION_GREEN_RATIO = 0.25f;      // Exp-test4_16 explosion
static const float EXPLOSION_SET_GREEN_RATIO = 0.22f;   // Exp-test, Exp-test4, museum and theatre explosions
static const float FLAMES_GREEN_RATIO = 0.4f;           // Flames_Upright, Low_Flames
static const float EXPLOSION_ANIM_GREEN_RATIO = 0.36f;  // fx_Explosion2Big
static const float TORCH_GREEN_RATIO = 0.2f;            // Torch_RGB
static const float FIRE_GREEN_RATIO = 0.3f;             // Flaming_Torch_RGB, Low_Flames

// 8-bit flipbook fire textures store red at 1 across their bright body while green keeps rising. Outside Vanilla,
// rebuild red there from green, using the texture's green / red ratio measured below 1. Texels with blue (white, gray)
// are unchanged.
float3 RebuildClippedRed(float3 texel, float green_ratio) {
  if (RENODX_TONE_MAP_TYPE == renodx::draw::TONE_MAP_TYPE_VANILLA) return texel;
  const float flame = smoothstep(0.9f, 1.f, texel.r) * (1.f - smoothstep(0.1f, 0.3f, texel.b));
  texel.r = lerp(texel.r, max(texel.r, texel.g / green_ratio), flame);
  return texel;
}

// Corrects a green-heavy particle color over a yellow fire texture. The original clip turned it yellow once its layers
// summed past white. Outside Vanilla, use the hue that the color has with green limited to red (OKLab hue).
float3 YellowFireHue(float3 color) {
  if (RENODX_TONE_MAP_TYPE == renodx::draw::TONE_MAP_TYPE_VANILLA) return color;
  color = max(0.f, color);
  return renodx::color::correct::HueOKLab(color, float3(color.r, min(color.g, color.r), color.b));
}

// Glows and reflections clamp their color at 1 although their inputs go far above it. Apply that clamp only in Vanilla.
float3 ClampGlow(float3 color) {
  if (RENODX_TONE_MAP_TYPE == renodx::draw::TONE_MAP_TYPE_VANILLA) return saturate(color);
  return max(0.f, color);
}

// Renders a pass's encoded output. Decode it as sRGB like Vanilla, then apply Gamma Correction to show it as a 2.2
// display would. Prism tone maps and grades it, and None applies only Exposure. The passes themselves apply Vanilla's
// clip at white.
float3 RenderEncoded(float3 encoded) {
  float3 color = renodx::color::srgb::DecodeSafe(encoded);
  [branch]
  if (RENODX_TONE_MAP_TYPE == CUSTOM_TONE_MAP_TYPE_PRISM) {
    float peak = max(1.f, RENODX_PEAK_WHITE_NITS / RENODX_DIFFUSE_WHITE_NITS);
    if (RENODX_GAMMA_CORRECTION == renodx::draw::GAMMA_CORRECTION_GAMMA_2_2) {
      peak = renodx::color::correct::Gamma(peak, true, 2.2f);
    }
    renodx::tonemap::prism::Config prism_config = renodx::tonemap::prism::config::CreateResolved(
        peak, 0.18f, 0.18f, PRISM_INSET, PRISM_OUTSET, PRISM_INSET_TO_XYZ);
    prism_config.highlight_intensity = RENODX_TONE_MAP_HIGHLIGHTS;
    prism_config.shadow_brightness = RENODX_TONE_MAP_SHADOWS;
    prism_config.contrast = RENODX_TONE_MAP_CONTRAST;
    prism_config.saturation = RENODX_TONE_MAP_SATURATION;
    prism_config.highlight_definition = CUSTOM_HIGHLIGHT_DEFINITION;
    prism_config.shadow_softness = CUSTOM_SHADOW_SOFTNESS;
    prism_config.deep_shadow = CUSTOM_DEEP_SHADOW;
    prism_config.highlight_saturation = CUSTOM_HIGHLIGHT_SATURATION;
    prism_config.blowout = CUSTOM_BLOWOUT;
    prism_config.shoulder_mode = renodx::tonemap::prism::SHOUDER_CINFINITY_ROLLOFF;
    prism_config.gamut_compression_mode = renodx::tonemap::prism::GAMUT_CLIP_BT2020;
    color = renodx::tonemap::prism::BT709(color * RENODX_TONE_MAP_EXPOSURE, prism_config);
  } else if (RENODX_TONE_MAP_TYPE != renodx::draw::TONE_MAP_TYPE_VANILLA) {
    renodx::draw::Config draw_config = renodx::draw::BuildConfig();
    draw_config.tone_map_highlights = 1.f;
    draw_config.tone_map_shadows = 1.f;
    draw_config.tone_map_contrast = 1.f;
    draw_config.tone_map_saturation = 1.f;
    color = renodx::draw::ToneMapPass(color, draw_config);
  }
  return renodx::draw::RenderIntermediatePass(color);
}

// Detects garbage shader output: a channel far below 0, or infinite. Materials can write small negatives that the DOF
// lerp needs, and garbage values are far below those.
bool IsGarbageColor(float3 color) {
  return any(color < -0.5f) || any(isinf(color));
}

#endif  // SRC_GAMES_BATMANAC_COMMON_HLSLI_
