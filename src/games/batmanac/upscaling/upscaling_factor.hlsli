// Shared by the passes that write a tessellated draw's patch factors into the factor target.

#include "../shared.h"

struct FactorVertex {
  float4 factors : FACTORS;
  // The domain location's first coordinate: 1 only at the patch's first corner.
  float corner : CORNER;
  uint patch : PATCH;
};

struct FactorPoint {
  float4 position : SV_Position;
  float4 factors : FACTORS;
};
