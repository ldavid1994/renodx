// XeGTAO setup for GT-VBAO, with full-precision view depths and XeGTAO's default constants compiled in.
// Every pass reads the same constant buffer: XeGTAO's constants, then the scene depth's linearization for the normal
// from depth, and the bitmask's thickness in world units.

#define XE_GTAO_USE_HALF_FLOAT_PRECISION 0
#define XE_GTAO_FP32_DEPTHS              1
// The one engine macro that XeGTAO needs, from its sample's vaShared.hlsl.
#define VA_SATURATE                      saturate
#include "./XeGTAO.h"

cbuffer GtvbaoConstants : register(b0) {
  GTAOConstants consts;
  float depth_scale;
  float depth_offset;
  float thickness;
  float constants_padding;
}

#include "./XeGTAO.hlsli"
