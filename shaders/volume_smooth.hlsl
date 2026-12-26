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
struct Filter { uint history; };
[[vk::push_constant]] ConstantBuffer<Filter> config;
[[vk::binding(3)]] ConstantBuffer<ClusterParameters> grid;
[[vk::binding(4)]] ConstantBuffer<Reprojection> repro;
[[vk::binding(5)]] ConstantBuffer<Viewport> viewport;
[[vk::binding(6)]] Texture3D<float4> prior;
[[vk::binding(7)]] Texture2D<float> previousEnd;
[[vk::binding(8)]] StructuredBuffer<float> exposure;
[[vk::binding(9)]] StructuredBuffer<float> oldExposure;
#include "volume_history.hlsli"

// Filter the noisy indirect estimate independently of direct visibility.
// In a stationary view a probe sees many different directions over time.
// Reduce the history weight as the camera moves. Test the previous depth
// and keep today's validity weights, so a moving silhouette cannot turn
// a missing probe into a black one or uncover stale light.
float4 stabilize(float4 current,uint3 id,uint3 size) {
    if(config.history==0 || repro.row[9].w!=0 || current.w<=0)return current;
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
    float confidence=saturate(old.w*5)/(1+0.003125*dot(motion,motion));
    float3 L=old.rgb*(scale*current.w/old.w);
    return float4(lerp(current.rgb,min(64000*current.w,L),0.95*confidence),current.w);
}

[numthreads(8,8,1)]
void main(uint3 id:SV_DispatchThreadID) {
    uint3 size,src;
    filtered.GetDimensions(size.x,size.y,size.z);
    if(any(id>=size))return;
    radiance.GetDimensions(src.x,src.y,src.z);
    float3 center=float3(id.xy*2+1,id.z+0.5);
    float3 step=1.0/src;
    float4 sum=0;
    [unroll]for(int y=-2;y<=2;y++){
        float wy=3-abs(y);
        [unroll]for(int x=-2;x<=2;x++){
            float wx=3-abs(x);
            float3 tap=center+float3(2*x,2*y,0);
            sum+=radiance.SampleLevel(linearClamp,tap*step,0)*(wx*wy);
        }
    }
    filtered[id]=stabilize(sum*(1.0/81),id,size);
}
