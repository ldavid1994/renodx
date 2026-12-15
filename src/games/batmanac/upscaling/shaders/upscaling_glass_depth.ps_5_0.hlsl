// Writes the device depth of a glass draw into the glass depth target, which keeps the nearest pane by MIN blending.
// The add-on moves the SV_Position input to the register the game vertex shader writes it to.

float main(float4 position: SV_Position) : SV_Target0 {
  return position.z;
}
