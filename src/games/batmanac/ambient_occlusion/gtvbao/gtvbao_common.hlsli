// XeGTAO for GT-VBAO: full-precision view depths, XeGTAO's default constants compiled in, and the constant buffer every
// pass reads: XeGTAO's constants, then the scene depth's linearization for the normal from depth and the bitmask's
// thickness in world units.

#define XE_GTAO_USE_HALF_FLOAT_PRECISION 0
#define XE_GTAO_FP32_DEPTHS              1
// XeGTAO's one engine macro, from its sample's vaShared.hlsl.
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
