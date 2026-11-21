// Emits one point per patch at its texel of the factor target: from the tessellated triangles that hold the patch's
// first corner (one or two), which every patch the hull shader does not cull has.

#include "./upscaling_factor.hlsli"

[maxvertexcount(3)]
void main(triangle FactorVertex input[3], inout PointStream<FactorPoint> points) {
  for (uint i = 0u; i < 3u; ++i) {
    if (input[i].corner != 1.f) continue;
    const uint2 texel = uint2(input[i].patch % TESSELLATION_FACTOR_TARGET_WIDTH, input[i].patch / TESSELLATION_FACTOR_TARGET_WIDTH);
    const float2 size = float2(TESSELLATION_FACTOR_TARGET_WIDTH, TESSELLATION_FACTOR_TARGET_HEIGHT);
    FactorPoint output;
    output.position = float4((texel + 0.5f) / size * float2(2.f, -2.f) + float2(-1.f, 1.f), 0.f, 1.f);
    output.factors = input[i].factors;
    points.Append(output);
  }
}
