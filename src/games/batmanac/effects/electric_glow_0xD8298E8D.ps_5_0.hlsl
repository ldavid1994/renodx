// Electric discharge glow 0xD8298E8D: inputs of one vertex factory, passed to the shared material.

#include "./particle_glow.hlsli"

void main(
    float texcoord10: TEXCOORD10,
    float4 uv: TEXCOORD0,
    float4 particle_color: TEXCOORD1,
    float4 fog: TEXCOORD4,
    float4 texcoord6: TEXCOORD6,
    float4 screen_position: TEXCOORD5,
    uint is_front_face: SV_IsFrontFace0,
    out float4 o0: SV_Target0,
    out float4 o1: SV_Target1,
    out float4 o2: SV_Target2) {
  o0 = float4(ElectricGlow(uv.xy, particle_color, fog.w, screen_position), 0);
  o1 = 0;
  o2 = 0;
}
