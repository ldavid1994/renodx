// Writes a patch's tessellation factors (three edges, inside) into its texel of the factor target.

#include "./upscaling_factor.hlsli"

float4 main(FactorPoint input) : SV_Target0 {
  return input.factors;
}
