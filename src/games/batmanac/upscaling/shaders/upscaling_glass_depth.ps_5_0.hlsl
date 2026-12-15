// Writes a glass draw's device depth into the glass depth target, whose MIN blend keeps the nearest pane. The add-on
// moves the SV_Position input to the register that the game's vertex shader writes.

float main(float4 position: SV_Position) : SV_Target0 {
  return position.z;
}
