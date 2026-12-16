// Bokeh depth of field, half-resolution gather of the layer that GATHER_NEAR selects. Each sample spreads over everything
// within its own blur radius.

#include "./bokeh_dof.hlsli"

#define PI 3.14159265f
// Cosine and sine of the angle between one pair and the next. It is half the golden angle, since a pair repeats after half
// a turn: 1.19998162 radians.
#define PAIR_ROTATION float2(0.362374890f, 0.932032424f)
// Each kernel's radius as a share of the last one's, and the sample spacing in full-resolution pixels that is fine enough
// for any disc. Mip 0's texels are 2 pixels wide.
#define FINER_KERNEL_RATIO 0.5f
#define FINEST_SPACING 2.5f
// Share of a kernel's radius limit where the next kernel starts to take over. It has taken over at the limit.
#define KERNEL_FADE_START 0.75f
// Ratio of two blur radii below which they belong to different surfaces, and the one from which they belong to the same.
#define OTHER_SURFACE_RATIO 0.5f
#define SAME_SURFACE_RATIO 0.8f

// The scene before depth of field, the prefiltered layer, the largest and smallest near and far radius that reach each
// tile, and the layer's squared blur.
Texture2D<float4> scene_texture : register(t0);
Texture2D<float4> layer_texture : register(t1);
Texture2D<float4> tile_radii : register(t2);
Texture2D<float> squared_blur_texture : register(t3);
RWTexture2D<float4> output : register(u0);
SamplerState clamp_sampler : register(s0);

struct Kernel {
  float2 center;
  float2 half_size;
  // Radius of a full blur.
  float max_radius;
  // Samples in a disc with a radius of 1 pixel, and on its rim, which fades over about one spacing.
  float samples_per_area;
  float samples_per_rim;
  // Mip whose texels are about as wide as the distance between samples. A whole mip needs half the texture reads.
  float mip;
  // Blur radii that this kernel counts, 0 for no limit. Another kernel counts the rest.
  float lower_radius;
  float upper_radius;
  // Blur radius of the pixel under the center.
  float center_radius;
};

// Colors multiplied by the share of the pixel that they cover, with the share in alpha. front and behind hold the far
// surfaces blurred clearly less and clearly more than the pixel's own.
struct Surfaces {
  float4 front;
  float4 same;
  float4 behind;
};

// position is the sample's distance from the center in samples: 0 at the center and 2n for the nth pair.
void AddSample(inout Surfaces surfaces, Kernel kernel, float2 uv, float position, bool sort_surfaces) {
  const float4 texel = layer_texture.SampleLevel(clamp_sampler, uv, kernel.mip);
  // The layer may cover the texel only partly. The squared blur over the blur is the true blur of its surface.
  const float radius = (texel.a > 0.f) ? squared_blur_texture.SampleLevel(clamp_sampler, uv, kernel.mip) / texel.a * kernel.max_radius : 0.f;
  if (!(radius > 0.f)) return;
  // A disc holds disc_samples samples and fades over rim_samples samples around that position.
  const float disc_samples = kernel.samples_per_area * radius * radius;
  const float rim_samples = max(kernel.samples_per_rim * radius, 1.f);
  const float covered = saturate((disc_samples - position) / rim_samples + 0.5f);
  if (!(covered > 0.f)) return;
  // Exact sum of that weight over the kernel: the center, the pairs fully inside, and the evenly falling ones on the rim.
  // Dividing by it makes the coverage independent of the kernel's size.
  const float full_pairs = max(floor((disc_samples - 0.5f * rim_samples) * 0.5f), 0.f);
  const float rim_pairs = max(ceil((disc_samples + 0.5f * rim_samples) * 0.5f) - 1.f - full_pairs, 0.f);
  const float rim_weight = (disc_samples - (2.f * full_pairs + 1.f + rim_pairs)) / rim_samples + 0.5f;
  const float weight_sum = saturate(disc_samples / rim_samples + 0.5f) + 2.f * (full_pairs + rim_pairs * rim_weight);
  const float share = texel.a * kernel.max_radius / radius;
  const float above_lower = (kernel.lower_radius > 0.f) ? saturate((radius / kernel.lower_radius - KERNEL_FADE_START) / (1.f - KERNEL_FADE_START)) : 1.f;
  const float above_upper = (kernel.upper_radius > 0.f) ? saturate((radius / kernel.upper_radius - KERNEL_FADE_START) / (1.f - KERNEL_FADE_START)) : 0.f;
  const float4 light = float4(texel.rgb / texel.a, 1.f) * (covered * share / weight_sum * above_lower * (1.f - above_upper));
#if GATHER_NEAR
  surfaces.same += light;
#else
  if (sort_surfaces) {
    // The two shares mirror each other, so a pixel on either side of an outline sorts both surfaces the same way.
    const float front = saturate((SAME_SURFACE_RATIO - radius / kernel.center_radius) / (SAME_SURFACE_RATIO - OTHER_SURFACE_RATIO));
    const float behind = saturate((SAME_SURFACE_RATIO - kernel.center_radius / radius) / (SAME_SURFACE_RATIO - OTHER_SURFACE_RATIO));
    surfaces.front += light * front;
    surfaces.same += light * (1.f - front - behind);
    surfaces.behind += light * behind;
  } else {
    surfaces.same += light;
  }
#endif
}

// Sums every kernel around a texel. largest_radius and smallest_radius are the layer's blur radii that reach the tile.
Surfaces GatherSurfaces(uint2 position, float max_radius, float largest_radius, float smallest_radius, float center_radius, bool sort_surfaces) {
  Surfaces surfaces = (Surfaces)0;
  Kernel kernel = (Kernel)0;
  output.GetDimensions(kernel.half_size.x, kernel.half_size.y);
  kernel.center = (position + 0.5f) / kernel.half_size;
  kernel.max_radius = max_radius;
  kernel.center_radius = center_radius;
  // One sample's spacing as a share of the spiral's radius.
  const float relative_spacing = sqrt(PI / (CUSTOM_DOF_SAMPLES + 1.f));
  float kernel_radius = max_radius;
  bool is_finest = false;
  // The samples of one kernel are too far apart for much smaller discs, so finer kernels count those. Kernel sizes do
  // not depend on the tile, which keeps the blur continuous across tiles.
  [loop]
  while (!is_finest) {
    const float finer_radius = kernel_radius * FINER_KERNEL_RATIO;
    // Half a spacing past the largest disc, for its soft rim.
    const float spiral_radius = kernel_radius / (1.f - 0.5f * relative_spacing);
    const float spacing = spiral_radius * relative_spacing;
    kernel.samples_per_area = (CUSTOM_DOF_SAMPLES + 1.f) / (spiral_radius * spiral_radius);
    kernel.samples_per_rim = 2.f * PI / spacing;
    // Mip 0 has 2-pixel texels. Lean towards the coarser mip, since gaps show more than softness.
    kernel.mip = max(0.f, floor(log2(spacing * 0.5f) + 0.75f));
    is_finest = spacing <= FINEST_SPACING;
    kernel.lower_radius = is_finest ? 0.f : finer_radius;
    kernel.upper_radius = (kernel_radius < max_radius) ? kernel_radius : 0.f;
    [branch]
    if (is_finest || largest_radius > finer_radius * KERNEL_FADE_START) {
      AddSample(surfaces, kernel, kernel.center, 0.f, sort_surfaces);
      // Pairs of opposite samples along a golden-angle spiral keep the blur centered at any radius.
      float2 direction = float2(1.f, 0.f);
      [loop]
      for (float position = 2.f; position <= CUSTOM_DOF_SAMPLES; position += 2.f) {
        const float distance = spiral_radius * sqrt(position / (CUSTOM_DOF_SAMPLES + 1.f));
        const float2 offset = direction * distance * 0.5f / kernel.half_size;
        AddSample(surfaces, kernel, kernel.center + offset, position, sort_surfaces);
        AddSample(surfaces, kernel, kernel.center - offset, position, sort_surfaces);
        direction = float2(direction.x * PAIR_ROTATION.x - direction.y * PAIR_ROTATION.y, direction.x * PAIR_ROTATION.y + direction.y * PAIR_ROTATION.x);
      }
    }
    // The finer kernels count nothing here. This one keeps its limit, as in the tiles that run them.
    if (smallest_radius >= finer_radius) break;
    kernel_radius = finer_radius;
  }
  return surfaces;
}

// Opacity of a surface that covers this share of a pixel. A straight outline covers half of the disc, so doubling makes
// the surface opaque there and hides the outline in the sharp scene.
float Opacity(float share) {
  return saturate(2.f * share);
}
