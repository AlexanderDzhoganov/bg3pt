// Weathered cutout surfaces. The first layer's texture has the holes.
// A second, opaque layer is projected in world space. Keep the two
// camera cutaway segments out of the physical coverage of the wall.
#include "coverage_bits.hlsli"
struct View { float4 row[14]; };
struct Material { float4 origin, scales, edges; };
struct Draw {uint source,first;};
[[vk::push_constant]] ConstantBuffer<Draw> draw;
[[vk::binding(2)]] ConstantBuffer<View> view;
[[vk::binding(3)]] ConstantBuffer<Material> material;
[[vk::binding(4)]] Texture2D<float4> baseLayer;
[[vk::binding(5)]] Texture2D<float4> weather;
[[vk::binding(6)]] SamplerState linearRepeat;

float projectedWeight(float3 pos, float3 normal, float2 uv) {
    float shift=weather.SampleLevel(linearRepeat,uv,0).g-.5;
    float3 n=normal*rsqrt(max(dot(normal,normal),1e-10))+shift*float3(0,.4,.8);
    // Compare the normalized weights without underflow on diagonals.
    float3 axis=max(abs(n),1e-4);
    axis=pow(axis/max(axis.x,max(axis.y,axis.z)),160);
    float3 dominant=step(.5*(axis.x+axis.y+axis.z),axis);
    float3 p=(pos+view.row[13].xyz+material.origin.xyz)*material.scales.z;
    p.y=-p.y;
    float2 coord=p.zy*dominant.x+p.xz*dominant.y+p.xy*dominant.z;
    float level=weather.SampleLevel(linearRepeat,coord,0).r;
    float edge=material.scales.w, width=material.edges.y;
    if(abs(width)<1e-6)return level<edge?1:0;
    float t=saturate((edge-level)/width);
    return t*t*(3-2*t);
}
[numthreads(8,8,1)]
void main(uint2 group:SV_GroupID,uint2 cell:SV_GroupThreadID,uint lane:SV_GroupIndex) {
    float3 w=startCoverage(lane,cell);
    uint start=(draw.source+group.x)*3;
    Attribute a=fetch(start),b=fetch(start+1),c=fetch(start+2);
    float2 uv=a.uv*w.x+b.uv*w.y+c.uv*w.z;
    float3 pos=a.control.xyz*w.x+b.control.xyz*w.y+c.control.xyz*w.z;
    float3 normal=a.normal*w.x+b.normal*w.y+c.normal*w.z;
    float4 base=baseLayer.SampleLevel(linearRepeat,uv*material.scales.x,0);
    float weight=projectedWeight(pos,normal,uv);
    bool solid=lerp(base.a,1,weight)>=.5;
    float3 albedo=baseLayer.SampleLevel(linearRepeat,(a.uv+b.uv+c.uv)*(material.scales.x/3),0).rgb;
    finishCoverage(lane,draw.first+group.x,solid,albedo,albedo);
}
