// The directional source can have an authored, moving opacity layer.
// Project it once into the same world-space grid used for cloud shadows.
// Surface, fog and bounce rays still perform their own visibility tests.
#include "view.hlsli"
#include "sky_layout.hlsli"
[[vk::binding(0)]] ConstantBuffer<Lighting> world;
[[vk::binding(1)]] Texture2D<float4> maskA;
[[vk::binding(2)]] Texture2D<float4> maskB;
[[vk::binding(3)]] SamplerState wrapLinear;
[[vk::binding(4)]] RWStructuredBuffer<uint> field;

bool coordinates(float3 origin,uint layer,out float2 uv) {
    float4 shell=world.row[19+layer*2];
    float4 offset=world.row[20+layer*2];
    float3 dir=world.row[17+layer].xyz;
    uv=0;
    float n=dot(dir,dir);
    if(!(n>0.5 && n<1.5 && shell.z>0 && abs(shell.w)>0))return false;
    dir*=rsqrt(n);
    float3 p=origin+offset.xyz;
    p.y-=offset.w;
    // Intersect a sphere centred one radius below the layer origin.
    // Avoid cancellation near the ground on the very large sky shells.
    float b=dot(p,dir)+shell.z*dir.y;
    float c=dot(p,p)+2*shell.z*p.y;
    float d=b*b-c;
    if(d<0)return false;
    float t=b>0?-c/max(1e-5,b+sqrt(d)):sqrt(d)-b;
    uv=0.5+shell.xy+(p.xz+t*dir.xz)*(0.5*shell.w);
    // The projected sky textures run from east to west. Apply the
    // horizontal reflection to the fully offset texture coordinates.
    uv.x=1-uv.x;
    return all(isfinite(uv));
}

float rawShadow(uint2 p){
    return asfloat(field[RAW_CLOUD_SHADOW+p.y*SHADOW_WIDTH+p.x]);
}
float nearVolume(float2 p){
    // Local cells are always well inside the coarse field. Read its
    // immutable copy so grid writes may proceed in parallel.
    float2 delta=p-shadowAnchor(world.row[6].xz,SHADOW_SPAN);
    float2 xy=(delta/SHADOW_SPAN+0.5)*SHADOW_WIDTH-0.5;
    uint2 lo=uint2(xy);
    float2 f=frac(xy);
    return lerp(lerp(rawShadow(lo),rawShadow(lo+uint2(1,0)),f.x),
                lerp(rawShadow(lo+uint2(0,1)),rawShadow(lo+1),f.x),f.y);
}
[numthreads(8,8,1)]
void main(uint3 id:SV_DispatchThreadID) {
    uint i=id.y*SHADOW_WIDTH+id.x;
    bool localGrid=id.z!=0;
    float span=localGrid?NEAR_SHADOW_SPAN:SHADOW_SPAN;
    float3 origin=world.row[6].xyz;
    origin.xz=shadowAnchor(origin.xz,span)+(float2(id.xy)+0.5-SHADOW_WIDTH*0.5)*(span/SHADOW_WIDTH);
    float volume=1;
    if(world.row[15].z>0)
        volume=localGrid?nearVolume(origin.xz):rawShadow(id.xy);
    float blend=saturate(world.row[13].z);
    float opacity=0;
    float2 uv;
    bool valid=true;
    if(blend<1) {
        valid=coordinates(origin,0,uv);
        if(valid)opacity=(1-blend)*maskA.SampleLevel(wrapLinear,uv,0).r;
    }
    if(blend>0) {
        valid=coordinates(origin,1,uv) && valid;
        if(valid)opacity+=blend*maskB.SampleLevel(wrapLinear,uv,0).r;
    }
    // A projected sky is independent of the level's volumetric shadow
    // strength. A zero strength keeps the rendered cloud but lets the
    // authored layer alone determine its shadow on the ground.
    float direct=lerp(1,volume,saturate(world.row[15].z));
    float result=direct*(1-saturate(world.row[13].w*opacity));
    uint start=localGrid?NEAR_CLOUD_SHADOW:CLOUD_SHADOW;
    field[start+i]=asuint(valid && isfinite(result)?result:direct);
}
