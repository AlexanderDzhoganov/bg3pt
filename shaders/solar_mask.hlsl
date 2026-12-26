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

[numthreads(8,8,1)]
void main(uint2 xy:SV_DispatchThreadID) {
    uint i=xy.y*SHADOW_WIDTH+xy.x;
    float volume=asfloat(field[RAW_CLOUD_SHADOW+i]);
    float3 origin=world.row[6].xyz;
    const float cell=SHADOW_SPAN/SHADOW_WIDTH;
    origin.xz=(round(origin.xz/cell)+float2(xy)+0.5-SHADOW_WIDTH*0.5)*cell;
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
    field[CLOUD_SHADOW+i]=asuint(valid && isfinite(result)?result:direct);
}
