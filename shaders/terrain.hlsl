#include "texcoord.hlsli"
// Expand one immutable terrain patch in its local frame. Integer grid
// corners are shared by cells. An odd column represents the centre of a
// four-triangle fan. Holes suppress the whole fan, never just one vertex.
[[vk::binding(0)]] ByteAddressBuffer grid;
[[vk::binding(1)]] ByteAddressBuffer indices;
[[vk::binding(2)]] RWStructuredBuffer<float4> outputVertices;
[[vk::binding(3)]] Texture2D<float> heights;
[[vk::binding(4)]] Texture2D<float4> cells;

struct Patch {
    uint start,stride,first,indexSize;
    int base;
    uint bytes,triangles,maxVertices;
    float2 invSize;
    float scale,bias;
    float2 bounds,origin;
};
[[vk::push_constant]] ConstantBuffer<Patch> cfg;
uint readComponent(uint addr) {
    uint value=grid.Load(addr&~3u);
    if((cfg.bytes&255u)==4) return value;
    return (value>>((addr&3)*8)) & ((cfg.bytes&255u)==1 ? 255u : 65535u);
}

float sampleHeight(float2 coord) {
    // Match texel-centred sampling even for a tile with padded edges.
    uint2 size;
    heights.GetDimensions(size.x,size.y);
    float2 texel=clamp((coord+0.5)*cfg.invSize*float2(size)-0.5,0,float2(size-1));
    uint2 p=uint2(texel),q=min(p+1,size-1);
    float2 t=frac(texel);
    float a=lerp(heights[p],heights[uint2(q.x,p.y)],t.x);
    float b=lerp(heights[uint2(p.x,q.y)],heights[q],t.x);
    return lerp(a,b,t.y)*cfg.scale+cfg.bias;
}

[numthreads(128,1,1)]
void main(uint3 id:SV_DispatchThreadID) {
    uint tri=id.x+(32768*128)*id.y;
    if(tri>=cfg.triangles)return;
    float3 pos[3];
    bool valid=true;
    uint2 cellSize;
    cells.GetDimensions(cellSize.x,cellSize.y);
    [unroll] for(uint j=0;j<3;j++){
        uint addr=cfg.first+(3*tri+j)*cfg.indexSize;
        uint index=indices.Load(addr&~3u);
        if(cfg.indexSize==2)index=(index>>((addr&2)*8))&65535;
        index+=asuint(cfg.base);
        valid=valid && index<cfg.maxVertices;
        pos[j]=0;
        if(!valid)continue;
        addr=cfg.start+cfg.stride*index;
        uint x=readComponent(addr),z=readComponent(addr+(cfg.bytes&255u));
        bool centre=(x&1)!=0;
        float2 coord=cfg.origin+float2(0.5*x,z+(centre?0.5:0));
        valid=all(coord>=0) && all(coord<=cfg.bounds);
        if(valid && centre){
            uint2 cell=uint2(coord);
            valid=all(cell<cellSize) && cells[min(cell,cellSize-1)].a>=0.5;
        }
        if(valid){
            float height=sampleHeight(coord);
            valid=isfinite(height);
            pos[j]=float3(coord.x,height,coord.y);
        }
    }
    // Tile zero has no UVs. Use its low bit to distinguish a terrain hit
    // in the optional material probe without affecting ray visibility.
    uint tile=cfg.bytes>>8;
    [unroll]for(uint k=0;k<3;k++){
        // Each grid location is an integer or half integer in [0,64].
        // Preserve the outer edge exactly instead of wrapping to zero.
        uint2 ij=uint2(round(clamp(pos[k].xz-cfg.origin,0,64)*2));
        uint bits=terrainHeader(tile,ij);
        outputVertices[3*tri+k]=float4(valid?pos[k]:0,asfloat(bits));
    }
}
