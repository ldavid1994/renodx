// XeGTAO for GT-VBAO: full-precision view depths, XeGTAO default constants compiled in, and the constant buffer every
// pass reads: XeGTAO constants, then scene depth linearization for the normal from depth, and bitmask thickness in
// world units.

#define XE_GTAO_USE_HALF_FLOAT_PRECISION 0
#define XE_GTAO_FP32_DEPTHS              1
// The one engine macro XeGTAO needs, from vaShared.hlsl in its sample.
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
