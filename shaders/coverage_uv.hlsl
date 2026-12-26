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
    uint paintedTile;
    float scale;
};
[[vk::push_constant]] ConstantBuffer<Layout> cfg;
#include "vertex_fetch.hlsli"

[numthreads(128,1,1)]
void main(uint3 id:SV_DispatchThreadID) {
    uint i=id.x+(32768*128)*id.y;
    if(i>=cfg.total)return;
    if(cfg.paintedTile!=0){
        // The input is the colour draw's feedback, in triangle order.
        // Green vertex weights are nonnegative, so any positive corner
        // enables the mask throughout the triangle interior. Apply UV
        // scale before wrapping so fractional repeats cross seams.
        uint at=cfg.uvStart+i*108;
        float3 green=asfloat(uint3(texStream.Load(at+12),texStream.Load(at+48),texStream.Load(at+84)));
        uint3 encoded=0;
        if(any(green>0)){
            float2 a=asfloat(texStream.Load2(at))*cfg.scale;
            float2 b=asfloat(texStream.Load2(at+36))*cfg.scale;
            float2 c=asfloat(texStream.Load2(at+72))*cfg.scale;
            encoded=encodeUV(cfg.paintedTile,a,b,c);
        }
        uint outAt=cfg.outputStart+i*3;
        coords[outAt]=asfloat(encoded.xy);
        coords[outAt+1]=asfloat(uint2(encoded.z,0));
        return;
    }
    uint index=vertexIndex(i%cfg.vertices);
    float2 uv=asfloat(0x7fc00000);
    if(index<cfg.maxUV)uv=readUV(index);
    coords[cfg.outputStart+i]=uv;
}
