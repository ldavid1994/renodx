#ifndef SRC_GAMES_BATMANAC_PARTICLE_GLOW_HLSLI_
#define SRC_GAMES_BATMANAC_PARTICLE_GLOW_HLSLI_

// Particle, additive and electric discharge glow materials, shared by each material's vertex-factory variants. Each
// multiplies the particle color by a two-texture glow and fades it near the scene behind.

#include "../common.hlsli"

Texture2D<float4> t3 : register(t3);
Texture2D<float4> t2 : register(t2);
Texture2D<float4> t1 : register(t1);
Texture2D<float4> t0 : register(t0);
SamplerState s3_s : register(s3);
SamplerState s2_s : register(s2);
SamplerState s1_s : register(s1);
SamplerState s0_s : register(s0);

cbuffer cb2 : register(b2) {
  float4 cb2[5];
}

cbuffer cb0 : register(b0) {
  float4 cb0[2];
}

// Returns the view distance of the scene behind the particle (x) and of the particle itself (y).
float2 SceneAndParticleDistance(float4 screen_position) {
  float3 position = screen_position.xyw;
  if (cb2[4].x != 0) {
    float2 depth_scale_bias = t0.Sample(s1_s, float2(0.0625f, 0)).xy;
    if (screen_position.w != 1.f) {
      position.x = depth_scale_bias.x * (screen_position.w - depth_scale_bias.y) + screen_position.x;
    }
  }
  float2 scene_uv = (position.xy / position.z) * cb2[0].xy + cb2[0].wz;
  return float2(1.f / (t3.SampleLevel(s0_s, scene_uv, 0).w * cb2[1].z - cb2[1].w), position.z);
}

// Alpha-blended variant, with the fog applied to the color.
float4 ParticleGlow(float2 uv, float4 particle_color, float4 fog, float4 screen_position) {
  float4 particle = particle_color * (t1.SampleBias(s2_s, uv, 0).x * 0.5f + t2.SampleBias(s3_s, uv, 0).x);
  float3 color = ClampGlow(particle.rgb) + cb0[1].xyz;
  float2 distance = SceneAndParticleDistance(screen_position);
  float depth_fade = saturate((distance.x - distance.y) * 0.0133333337f);
  return float4(color * fog.w + fog.xyz, min(2.f, max(0.f, particle.a * depth_fade)));
}

// Additive variant, premultiplied by the faded alpha. The first glow texture is inset.
float3 AdditiveGlow(float2 uv, float4 particle_color, float fog_scale, float4 screen_position) {
  float glow = t1.SampleBias(s2_s, uv * 0.800000012f + 0.100000001f, 0).x * 0.5f + t2.SampleBias(s3_s, uv, 0).x;
  float4 particle = particle_color * glow;
  float3 color = ClampGlow(particle.rgb) + cb0[1].xyz;
  float2 distance = SceneAndParticleDistance(screen_position);
  float depth_fade = saturate((distance.x - distance.y) * 0.0133333337f);
  return color * fog_scale * min(2.f, max(0.f, particle.a * depth_fade));
}

// Additive like AdditiveGlow, but blue is scaled by 10 before the clamp, so it reaches the clamp first.
float3 ElectricGlow(float2 uv, float4 particle_color, float fog_scale, float4 screen_position) {
  float glow = t1.SampleBias(s2_s, uv, 0).x * 0.5f + t2.SampleBias(s3_s, uv, 0).x;
  float4 particle = particle_color * glow * float4(0.800000012f, 0.800000012f, 10.f, 0.800000012f);
  float3 color = ClampGlow(particle.rgb) + cb0[1].xyz;
  float2 distance = SceneAndParticleDistance(screen_position);
  float depth_fade = min(1.f, 0.00666699978f * abs(distance.y - distance.x));
  return color * fog_scale * min(2.f, max(0.f, depth_fade * particle.a));
}

#endif  // SRC_GAMES_BATMANAC_PARTICLE_GLOW_HLSLI_
