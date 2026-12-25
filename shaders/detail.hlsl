// Optional matched material and light samples before forward composition.
// One record per 2x2 quad at native 4K. Bounded and only run on request.
#include "view.hlsli"
[[vk::binding(0)]] ConstantBuffer<Camera> cam;
[[vk::binding(1)]] StructuredBuffer<float> exposure;
[[vk::binding(2)]] Texture2D<float2> normals;
[[vk::binding(3)]] Texture2D<float4> base;
[[vk::binding(4)]] Texture2D<float4> material;
[[vk::binding(5)]] Texture2D<float> depth;
[[vk::binding(6),vk::image_format("r11g11b10f")]] RWTexture2D<float3> diffuse;
[[vk::binding(7),vk::image_format("r11g11b10f")]] RWTexture2D<float3> specular;
[[vk::binding(8)]] RWStructuredBuffer<uint4> records;
[[vk::binding(9)]] Texture2D<float4> fiber;
struct Config {uint2 size;uint mode;uint frame;};
[[vk::push_constant]] ConstantBuffer<Config> config;

uint pair16(float2 v){
    uint2 h=f32tof16(v);
    return h.x|(h.y<<16);
}
uint rgba(float4 v){
    uint4 b=uint4(round(255*saturate(v)));
    return b.x|(b.y<<8)|(b.z<<16)|(b.w<<24);
}

[numthreads(8,8,1)]
void main(uint2 t:SV_DispatchThreadID) {
    if(any(t>=config.size))return;
    uint2 size;
    depth.GetDimensions(size.x,size.y);
    uint2 p=min(size-1,uint2((t+0.5)*size/config.size));
    uint index=2*(t.y*config.size.x+t.x);
    if(!index){
        records[0]=uint4(config.size,config.mode,config.frame);
        records[1]=uint4(size,asuint(exposure[0]),asuint(cam.row[12].y));
    }
    float3 d=diffuse[p],s=specular[p];
    records[2+index]=uint4(rgba(material[p]),rgba(sqrt(max(0,base[p]))),pair16(normals[p]),asuint(depth[p]));
    records[3+index]=uint4(pair16(d.rg),pair16(float2(d.b,s.r)),pair16(s.gb),rgba(fiber[p]));
}
