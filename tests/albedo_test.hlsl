struct Material { float4 tint; };
[[vk::binding(1,1)]] ConstantBuffer<Material> material;
[[vk::binding(2,1)]] Texture2D<float4> baseMap;
[[vk::binding(17,1)]] Texture2D<float4> detailMap;
[[vk::binding(7,0)]] SamplerState linearRepeat;
[[vk::binding(8,0)]] SamplerState linearClamp;
[[vk::binding(4,0)]] Texture2D<float4> oldLighting;
struct GBuffer {
    float4 extra:SV_Target0;
    float4 base:SV_Target1;
};
GBuffer main(float2 uv:TEXCOORD0, float3 view:TEXCOORD1) {
    GBuffer g;
    g.extra=oldLighting.Sample(linearClamp,view.xy)*view.z;
    g.base=baseMap.Sample(linearRepeat,uv)*material.tint+
           detailMap.Sample(linearClamp,uv*2)*material.tint.a;
    return g;
}
