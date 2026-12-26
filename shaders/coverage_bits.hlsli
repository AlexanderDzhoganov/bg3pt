// Match the two triangular windings decoded by the ray query.
[[vk::binding(0)]] ByteAddressBuffer attributes;
[[vk::binding(1)]] RWByteAddressBuffer masks;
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
float3 startCoverage(uint lane,uint2 cell) {
    if(lane<2)bits[lane]=0;
    GroupMemoryBarrierWithGroupSync();
    float2 q=(cell+1.0/3.0)/8;
    if(cell.x+cell.y>=8)q=1-q;
    return float3(1-q.x-q.y,q);
}
void finishCoverage(uint lane,uint target,bool opaque,float3 low,float3 high) {
    if(opaque)InterlockedOr(bits[lane>>5],1u<<(lane&31));
    GroupMemoryBarrierWithGroupSync();
    if(lane==0){
        float fraction=(countbits(bits[0])+countbits(bits[1]))/64.0;
        uint3 rgb=uint3(saturate(lerp(low,high,fraction))*63+.5);
        uint header=0x80000u|rgb.x|(rgb.y<<6)|(rgb.z<<12);
        masks.Store3(target*24,uint3(header,bits[0],bits[1]));
    }
}
