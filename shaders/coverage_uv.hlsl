#include "texcoord.hlsli"
// Skinned colour variants may only output clip coordinates. Recover the
// matching per-vertex coverage coordinates from the depth draw, in the
// same index and instance order as transform feedback.
[[vk::binding(0)]] ByteAddressBuffer indexStream;
[[vk::binding(1)]] ByteAddressBuffer texStream;
[[vk::binding(2)]] RWStructuredBuffer<float2> coords;
struct Layout {
    uint first,indexSize;
    int base;
    uint vertices,total,outputStart;
    uint uvStart,uvStride,format,maxUV;
};
[[vk::push_constant]] ConstantBuffer<Layout> cfg;
#include "vertex_fetch.hlsli"

[numthreads(128,1,1)]
void main(uint3 id:SV_DispatchThreadID) {
    uint i=id.x+(32768*128)*id.y;
    if(i>=cfg.total)return;
    uint index=vertexIndex(i%cfg.vertices);
    float2 uv=asfloat(0x7fc00000);
    if(index<cfg.maxUV)uv=readUV(index);
    coords[cfg.outputStart+i]=uv;
}
