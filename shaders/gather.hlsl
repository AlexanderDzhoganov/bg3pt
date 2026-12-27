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
    float2 uv[3];
    float4 blend[3];
    bool valid=cfg.tile!=0 && cfg.tile<0xfffffffeu;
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
                uint fmt=cfg.paintFormat&7;
                if(fmt==3)blend[j]=asfloat(paintStream.Load4(addr));
                else if(fmt==4){
                    uint2 raw=paintStream.Load2(addr);
                    blend[j]=float4(deltaUV(raw.x),deltaUV(raw.y));
                }else{
                    uint raw=paintStream.Load(addr);
                    float4 value=float4(raw&255,(raw>>8)&255,(raw>>16)&255,raw>>24)/255.0;
                    blend[j]=fmt==2?value.bgra:value;
                }
            }
        }
    }
    uint3 tex=uint3(cfg.tile==0xffffffffu?BLACK_BLOCKER:cfg.tile==0xfffffffeu?CAMERA_CUT:0,0,0);
    if(valid){
        if(cfg.paintFormat!=0)tex=encodePaint(cfg.tile,cfg.paintFormat>>3,uv[0],uv[1],uv[2],blend[0],blend[1],blend[2]);
        else tex=encodeUV(cfg.tile,uv[0],uv[1],uv[2]);
    }
    [unroll]for(uint k=0;k<3;k++)outputVertices[3*tri+k]=float4(pos[k],asfloat(tex[k]));
}
