// Analytic depth-only material for the runtime coverage linker.
struct Control {float4 cutoff;};
[[vk::binding(0,1)]] ConstantBuffer<Control> cfg;
[[vk::binding(1,1)]] Texture2D<float4> density;
[[vk::binding(7,0)]] SamplerState repeatUV;
void main(float4 at:SV_Position,float2 uv:TEXCOORD0,float4 weights:TEXCOORD1,float3 p:TEXCOORD2,float3 normal:TEXCOORD3) {
    float a=density.Sample(repeatUV,uv).a;
    float threshold=cfg.cutoff.x+dot(float4(at.y,weights.x,p.z,normal.y),cfg.cutoff.yyyy);
    if(uv.x*a<threshold)discard;
}
