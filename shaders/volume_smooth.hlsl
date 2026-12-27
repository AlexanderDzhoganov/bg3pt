// Gather incident indirect light on a coarser XY grid. A texel in the
// input is a weighted estimate and a validity bit. Each linear fetch
// averages a pair of rows and columns. Keep the weights until the last
// trilinear sample so foreground silhouettes cannot open dark holes.
[[vk::binding(0)]] Texture3D<float4> radiance;
[[vk::binding(1)]] SamplerState linearClamp;
[[vk::binding(2),vk::image_format("rgba16f")]] RWTexture3D<float4> filtered;

#include "sources.hlsli"
#include "view.hlsli"
struct Reprojection { float4 row[12]; };
[[vk::binding(3)]] ConstantBuffer<ClusterParameters> grid;
[[vk::binding(4)]] ConstantBuffer<Reprojection> repro;
[[vk::binding(5)]] ConstantBuffer<Viewport> viewport;
[[vk::binding(6)]] Texture3D<float4> prior;
[[vk::binding(7)]] Texture2D<float> previousEnd;
[[vk::binding(8)]] StructuredBuffer<float> exposure;
[[vk::binding(9)]] StructuredBuffer<float> oldExposure;
#include "volume_history.hlsli"
[[vk::push_constant]] ConstantBuffer<FogFilter> config;

// Filter the noisy indirect estimate independently of direct visibility.
// In a stationary view a probe sees many different directions over time.
// Reduce the history weight as the camera moves. Test the previous depth
// and keep today's validity weights, so a moving silhouette cannot turn
// a missing probe into a black one or uncover stale light.
float4 stabilize(float4 current,uint3 id,uint3 size) {
    if(!(config.flags&1) || repro.row[9].w!=0 || current.w<=0)return current;
    float3 span=float3(4,4,2);
    float3 center=min((id+0.5)*span,rcp(repro.row[9].xyz)-0.5);
    float3 location;
    float scale;
    if(!previousPosition(center,location,scale))return current;
    float4 old=prior.SampleLevel(linearClamp,location/(span*size),0);
    if(!(old.w>0.001) || !all(isfinite(old)))return current;
    float3 motion=(location-center)/span;
    // The tap has already been reprojected in 3D and depth tested.
    // Let valid indirect light survive an orbit across a few cells.
    float confidence=saturate(old.w*5)/(1+0.001*dot(motion,motion));
    float3 L=old.rgb*(scale*current.w/old.w);
    float retention=lerp(0.95,0.91,config.settling);
    return float4(lerp(current.rgb,min(64000*current.w,L),retention*confidence),current.w);
}

// Near the eye, adjacent rays run through almost the same material.
// A camera turn can move the closest probes completely out of history.
// Widen only the indirect estimate over the first three depth slabs.
// Each group shares one tile and the horizontal part of the tent filter.
static const uint maxRadius=8;
static const uint pitch=8+2*(maxRadius-1);
groupshared float4 tile[pitch][pitch];
groupshared float4 rows[pitch][8];

[numthreads(8,8,1)]
void main(uint3 id:SV_DispatchThreadID,uint2 lane:SV_GroupThreadID) {
    uint3 size,src;
    filtered.GetDimensions(size.x,size.y,size.z);
    if(id.z>=size.z)return;
    radiance.GetDimensions(src.x,src.y,src.z);
    uint radius=max(3,8-2*min(id.z,3));
    uint margin=radius-1;
    uint span=8+2*margin;
    float2 first=(float2(id.xy-lane)-margin)*2+1;
    float3 step=1.0/src;
    [loop]for(uint y=lane.y;y<span;y+=8){
        [loop]for(uint x=lane.x;x<span;x+=8){
            float3 tap=float3(first+float2(x,y)*2,id.z+0.5);
            tile[y][x]=radiance.SampleLevel(linearClamp,tap*step,0);
        }
    }
    GroupMemoryBarrierWithGroupSync();
    [loop]for(uint y=lane.y;y<span;y+=8){
        uint x=lane.x+margin;
        float4 row=tile[y][x]*radius;
        [loop]for(uint d=1;d<radius;d++)
            row+=(tile[y][x-d]+tile[y][x+d])*(radius-d);
        rows[y][lane.x]=row;
    }
    GroupMemoryBarrierWithGroupSync();
    if(any(id.xy>=size.xy))return;
    uint center=lane.y+margin;
    float4 sum=rows[center][lane.x]*radius;
    [loop]for(uint j=1;j<radius;j++)
        sum+=(rows[center-j][lane.x]+rows[center+j][lane.x])*(radius-j);
    // Each one-dimensional tent sums to the square of its radius.
    float unit=1.0/(radius*radius);
    filtered[id]=stabilize(sum*(unit*unit),id,size);
}
