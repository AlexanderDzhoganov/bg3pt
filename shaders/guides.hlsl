#include "view.hlsli"
[[vk::binding(0)]] ConstantBuffer<Lighting> light;
[[vk::binding(1)]] ConstantBuffer<Viewport> viewport;
[[vk::binding(2)]] Texture2D<float2> normals;
[[vk::binding(3)]] Texture2D<float4> base;
[[vk::binding(4)]] Texture2D<float4> material;
[[vk::binding(5)]] Texture2D<float> depth;
[[vk::binding(6),vk::image_format("rgba8")]] RWTexture2D<float4> diff;
[[vk::binding(7),vk::image_format("rgba8")]] RWTexture2D<float4> spec;
[[vk::binding(8),vk::image_format("rgba16f")]] RWTexture2D<float4> norm;
[[vk::binding(9),vk::image_format("r16f")]] RWTexture2D<float> hitT;
[[vk::binding(10)]] RaytracingAccelerationStructure scene;
struct Config{uint2 size;};
[[vk::push_constant]] ConstantBuffer<Config> config;

[numthreads(8,8,1)]
void main(uint2 pixel:SV_DispatchThreadID) {
    if(any(pixel>=config.size))return;
    float z=depth[pixel];
    if(z<=0 || z>=0.99999){
        diff[pixel]=float4(0.5,0.5,0.5,1);
        spec[pixel]=float4(0,0,0,1);
        norm[pixel]=0;
        hitT[pixel]=65504;
        return;
    }
    float2 uv=((pixel+0.5)/float2(config.size)-viewport.row[0].zw)/viewport.row[0].xy;
    float3 p=cameraRay(uv,light.row[7].xyz,light.row[8].xyz,light.row[9].xyz)*z;
    float3 n=normalize(inWorld(decodeNormal(normals[pixel]),light.row[3].xyz,light.row[4].xyz,light.row[5].xyz));
    float3 v=normalize(-p);
    float4 m=material[pixel];
    float3 a=base[pixel].rgb;
    float metal=(uint(round(255*m.w))&7)==5?0:m.z;
    float3 f0=lerp(0.16*m.y*m.y,a,metal);
    float rough=saturate(m.x);
    float3 grazing=max(1-rough,f0);
    float3 albedo=f0+(grazing-f0)*pow(1-saturate(dot(n,v)),5);
    diff[pixel]=float4(a*(1-metal),1);
    spec[pixel]=float4(albedo,1);
    norm[pixel]=float4(n,rough);
    float t=65504;
    if(rough<0.7){
        RayDesc ray;
        ray.Origin=p+n*max(0.002,0.00015*length(p));
        ray.Direction=reflect(-v,n);
        ray.TMin=0.001;
        ray.TMax=500;
        RayQuery<RAY_FLAG_FORCE_OPAQUE> q;
        q.TraceRayInline(scene,RAY_FLAG_NONE,7,ray);
        while(q.Proceed()){}
        if(q.CommittedStatus()==COMMITTED_TRIANGLE_HIT)t=q.CommittedRayT();
    }
    hitT[pixel]=t;
}
