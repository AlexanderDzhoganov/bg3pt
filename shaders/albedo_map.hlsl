// The sampled call marks the point where the UV-only colour function
// from the active G-buffer pass is linked. Never dispatch this unlinked.
[[vk::binding(30)]] Texture2D<float4> placeholder;
[[vk::binding(31)]] SamplerState placeholderSampler;
[[vk::binding(0)]] RWStructuredBuffer<uint> atlas;
struct Tile { uint width; };
[[vk::push_constant]] ConstantBuffer<Tile> cfg;

[numthreads(8,8,1)]
void main(uint2 t:SV_DispatchThreadID) {
    float2 uv=(t+0.5)/cfg.width;
    float3 colour=placeholder.SampleLevel(placeholderSampler,uv,0).rgb;
    if(!all(isfinite(colour)))colour=0;
    uint3 c=uint3(saturate(colour)*255+0.5);
    atlas[t.y*cfg.width+t.x]=c.x|(c.y<<8)|(c.z<<16)|0xfe000000u;
}
