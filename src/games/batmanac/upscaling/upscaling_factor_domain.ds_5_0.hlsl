// Hands each patch's tessellation factors, as the game's hull shader computed them, to the geometry shader that writes
// them into the factor target. Its input signatures are replaced by those of the game's domain shader for the draw.

#include "./upscaling_factor.hlsli"

struct ControlPoint {
  float4 position : POSITION;
};

struct PatchFactors {
  float edges[3] : SV_TessFactor;
  float inside : SV_InsideTessFactor;
};

[domain("tri")]
FactorVertex main(PatchFactors patch_factors, float3 location: SV_DomainLocation, uint patch: SV_PrimitiveID, const OutputPatch<ControlPoint, 3> control_points) {
  FactorVertex output;
  output.factors = float4(patch_factors.edges[0], patch_factors.edges[1], patch_factors.edges[2], patch_factors.inside);
  output.corner = location.x;
  output.patch = patch;
  return output;
}
