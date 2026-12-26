// The last stock shaft pass combines the effect and hands off a new
// full-resolution HDR image. Preserve the handoff even when the effect
// is disabled. Read exactly one already-lit texel, without the shaft mask.
[[vk::binding(3, 1)]] Texture2D<float4> sceneColor;

float4 main(float4 position : SV_Position) : SV_Target {
    return float4(sceneColor.Load(int3(position.xy, 0)).rgb, 1.0);
}
