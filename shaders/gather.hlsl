#include "texcoord.hlsli"
// Expand each rigid mesh on first use. Both the BLAS and secondary
// material evaluation use this immutable copy in object space.
[[vk::binding(0)]] ByteAddressBuffer positionStream;
[[vk::binding(1)]] ByteAddressBuffer indexStream;
[[vk::binding(2)]] RWStructuredBuffer<float4> outputVertices;
[[vk::binding(3)]] ByteAddressBuffer texStream;
[[vk::binding(4)]] ByteAddressBuffer paintStream;
struct Layout {
    uint start,stride,first,indexSize;
    int base;
    uint tile,triangles,maxVertices;
    uint uvStart,uvStride,format,maxUV;
    uint paintStart,paintStride,paintFormat,maxPaint;
};
[[vk::push_constant]] ConstantBuffer<Layout> cfg;

#include "vertex_fetch.hlsli"
[numthreads(128,1,1)]
void main(uint3 id:SV_DispatchThreadID) {
    uint tri=id.x+(32768*128)*id.y;
    if(tri>=cfg.triangles)return;
    float3 pos[3];
    float2 uv[3],blend[3];
    bool valid=cfg.tile!=0 && cfg.tile!=0xffffffffu;
    [unroll]for(uint j=0;j<3;j++){
        uint index=vertexIndex(tri*3+j);
        float3 p=0;
        if(index<cfg.maxVertices)p=asfloat(positionStream.Load3(cfg.start+cfg.stride*index));
        pos[j]=all(isfinite(p))?p:0;
        valid=valid && index<cfg.maxUV;
        uv[j]=0;
        if(valid)uv[j]=readUV(index);
        blend[j]=0;
        if(cfg.paintFormat!=0){
            valid=valid && index<cfg.maxPaint;
            if(valid){
                uint addr=cfg.paintStart+index*cfg.paintStride;
                uint raw=paintStream.Load(addr);
                if(cfg.paintFormat==3)blend[j]=asfloat(paintStream.Load2(addr));
                else if(cfg.paintFormat==4)blend[j]=deltaUV(raw);
                else blend[j]=float2((cfg.paintFormat==2?raw>>16:raw)&255,(raw>>8)&255)/255.0;
            }
        }
    }
    uint3 tex=uint3(cfg.tile==0xffffffffu?BLACK_BLOCKER:0,0,0);
    if(valid){
        if(cfg.paintFormat!=0)tex=encodePaint(cfg.tile,uv[0],uv[1],uv[2],blend[0],blend[1],blend[2]);
        else tex=encodeUV(cfg.tile,uv[0],uv[1],uv[2]);
    }
    [unroll]for(uint k=0;k<3;k++)outputVertices[3*tri+k]=float4(pos[k],asfloat(tex[k]));
}
