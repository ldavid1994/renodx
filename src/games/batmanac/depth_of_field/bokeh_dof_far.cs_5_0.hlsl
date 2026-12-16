// Bokeh depth of field, far gather.
// The output holds the blurred color multiplied by the bokeh's share in the pixel, with that share in alpha.

#define GATHER_NEAR 0
#include "./bokeh_dof_gather.hlsli"

// The tonemap uber pass's constant buffers.
cbuffer cb0 : register(b0) {
  float4 cb0[10];
}
cbuffer cb2 : register(b2) {
  float4 cb2[2];
}

// Blends two colors that are multiplied by their opacity, with the opacity in alpha.
float4 BlendOver(float4 front, float4 back) {
  return front + back * (1.f - front.a);
}

// Turns a color multiplied by its share of the pixel into one multiplied by its opacity.
float4 ApplyOpacity(float4 surface) {
  return (surface.a > 0.f) ? float4(surface.rgb / surface.a, 1.f) * Opacity(surface.a) : 0.f;
}

[numthreads(8, 8, 1)]
void main(uint3 group: SV_GroupID, uint3 id: SV_DispatchThreadID) {
  float4 result = 0.f;
  const float4 radii = tile_radii[group.xy];
  [branch]
  if (radii.y > BOKEH_SHARP_RADIUS) {
    uint2 scene_size;
    scene_texture.GetDimensions(scene_size.x, scene_size.y);
    const float max_radius = BokehMaxRadius(scene_size.y);
    // The prefiltered blur is smaller beside a surface in focus. Use the largest blur of the pixels under this one.
    const float radius = LargestBlur(scene_texture, clamp_sampler, id.xy, cb2[1], cb0[8], cb0[9]).x * max_radius;
    [branch]
    if (radius > BOKEH_SHARP_RADIUS) {
      float4 blended = 0.f;
      [branch]
      if (radii.w >= radii.y * SAME_SURFACE_RATIO) {
        // Every far surface in reach is blurred about as much, so there is nothing to sort.
        blended = GatherSurfaces(id.xy, max_radius, radii.y, radii.w, radius, false).same;
      } else {
        // Blend nearer surfaces over farther ones by opacity. A light then shows on a nearer surface only where that
        // surface's own blur lets it through, and no blur is cut at an outline.
        const Surfaces surfaces = GatherSurfaces(id.xy, max_radius, radii.y, radii.w, radius, true);
        // The prefilter fades lightly blurred surfaces. Undo that for the pixel's own surface, since it still hides the
        // ones behind it.
        const float4 own = surfaces.same / max(BokehBlend(radius), 0.001f);
        blended = BlendOver(ApplyOpacity(surfaces.front), BlendOver(ApplyOpacity(own), ApplyOpacity(surfaces.behind)));
      }
      // Beside a surface in focus, the blurred ones may not cover the whole pixel.
      if (blended.a > 0.f) {
        result = float4(blended.rgb / blended.a, 1.f) * BokehBlend(radius);
      }
    }
  }
  output[id.xy] = result;
}
