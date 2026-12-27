#include "texcoord.hlsli"
// Sample the currently resident base-colour layer of a BG3 virtual
// texture. The page table points to the nearest resident mip. Address it
// directly and do not request new pages from the game's streamer.
[[vk::binding(0)]] StructuredBuffer<float4> metadata;
[[vk::binding(1)]] Texture2D<float4> page;
[[vk::binding(2)]] Texture2DArray<float4> physical;
[[vk::binding(3)]] RWStructuredBuffer<uint> cache;
struct Parameters {float4 rect;uint table,cutoff,size;};
[[vk::push_constant]] ConstantBuffer<Parameters> cfg;
[numthreads(8,8,1)]
void main(uint2 pixel:SV_DispatchThreadID) {
    uint i=cfg.table*8;
    float4 table=metadata[i+3];
    float4 pool=metadata[i+4];
    float2 uv=cfg.rect.xy+cfg.rect.zw*((float2(pixel)+0.5)/cfg.size);
    uint address=pixel.y*cfg.size+pixel.x;
    uint2 extent;
    page.GetDimensions(extent.x,extent.y);
    float2 aspect=float2(1,table.y);
    uint2 cell=uint2(uv*(table.x*aspect));
    uint value=0xffffffff;
    if(table.z==2202 && all(cell<extent)){
        uint entry=asuint(page.Load(int3(cell,0)).x);
        float2 offset=float2((entry>>14)&1023,(entry>>4)&1023);
        float2 local=frac(uv*aspect*float(1u<<(entry&15)));
        float2 texcoord=(offset+local*metadata[i+2].xy)*pool.xy+pool.zw;
        uint3 size;
        physical.GetDimensions(size.x,size.y,size.z);
        uint3 px=uint3(uint2(texcoord*size.xy),(entry>>24)&127);
        if(all(px<size)){
            float4 t=physical.Load(int4(px,0));
            uint4 rgba=uint4(round(saturate(t)*255));
            // Bake the threshold once. The common visibility test keeps
            // using the high bit for every ray. Invalid pages still take
            // the unknown-coverage path.
            if(cfg.cutoff!=0)rgba.w=rgba.w>=cfg.cutoff?254u:0u;
            value=min(0xfffffffeu,rgba.x|(rgba.y<<8)|(rgba.z<<16)|(rgba.w<<24));
            if(value==TRANSMITTING_TEXEL)value^=1;
        }
    }
    cache[address]=value;
}
