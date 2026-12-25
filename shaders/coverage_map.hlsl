// The depth material is linked at pipeline creation. Compute one bit per
// subtriangle for a procedural discard test that cannot be baked in UVs.
// The two halves of an 8x8 square correspond to the two windings.
#include "view.hlsli"
[[vk::binding(0)]] ByteAddressBuffer attributes;
[[vk::binding(1)]] RWByteAddressBuffer masks;
// Bindings 2..6 belong to the linked coverage function.
[[vk::binding(7)]] StructuredBuffer<float4> projected;
[[vk::binding(8)]] ConstantBuffer<Lighting> light;
[[vk::binding(9)]] ConstantBuffer<Camera> eye;
// This interface is only present in the unlinked module. Its stores and
// load must be replaced with a single per-invocation function call.
[[vk::binding(15)]] RWStructuredBuffer<float4> arguments;
struct Draw {uint source,first; uint2 size; float4 low, high;};
[[vk::push_constant]] ConstantBuffer<Draw> draw;
groupshared uint bits[2];

struct Attribute {float2 uv;float4 control;float3 normal;};
Attribute fetch(uint i) {
    uint at=i*36;
    Attribute a;
    a.uv=asfloat(attributes.Load2(at));
    a.control=asfloat(attributes.Load4(at+8));
    a.normal=asfloat(attributes.Load3(at+24));
    return a;
}
[numthreads(8,8,1)]
void main(uint2 group:SV_GroupID,uint2 cell:SV_GroupThreadID,uint lane:SV_GroupIndex) {
    if(lane<2)bits[lane]=0;
    GroupMemoryBarrierWithGroupSync();
    uint tri=group.x;
    uint start=(draw.source+tri)*3;
    uint target=draw.first+tri;
    Attribute a=fetch(start),b=fetch(start+1),c=fetch(start+2);
    float2 q=(cell+1.0/3.0)/8;
    if(cell.x+cell.y>=8)q=1-q;
    float3 w=float3(1-q.x-q.y,q);
    float2 uv=a.uv*w.x+b.uv*w.y+c.uv*w.z;
    float4 control=a.control*w.x+b.control*w.y+c.control*w.z;
    float3 normal=a.normal*w.x+b.normal*w.y+c.normal*w.z;
    float4 clip=projected[3*target]*w.x+projected[3*target+1]*w.y+projected[3*target+2]*w.z;
    float3 corner=light.row[7].xyz;
    float3 right=(light.row[8].xyz-corner)*.25;
    float3 down=(light.row[9].xyz-corner)*.25;
    float3 pos=((corner+right+down)*clip.w+right*clip.x+down*clip.y)/eye.row[12].y;
    float invW=abs(clip.w)>1e-6?rcp(clip.w):0;
    float2 screen=clamp(.5+clip.xy*invW*float2(.5,-.5),-32.0,32.0)*draw.size;
    arguments[0]=float4(uv,0,0);
    arguments[1]=control;
    arguments[2]=float4(pos,1);
    arguments[3]=float4(normal,0);
    arguments[4]=float4(screen,clip.z*invW,invW);
    float opaque=arguments[5].x;
    if(opaque>0.5)InterlockedOr(bits[lane>>5],1u<<(lane&31));
    GroupMemoryBarrierWithGroupSync();
    if(lane==0){
        float fraction=(countbits(bits[0])+countbits(bits[1]))/64.0;
        uint3 rgb=uint3(saturate(lerp(draw.low.rgb,draw.high.rgb,fraction))*63+.5);
        uint header=0x80000u|rgb.x|(rgb.y<<6)|(rgb.z<<12);
        masks.Store3(target*24,uint3(header,bits[0],bits[1]));
    }
}
