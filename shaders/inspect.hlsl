#include "view.hlsli"
[[vk::binding(0)]] ConstantBuffer<Lighting> world;
[[vk::binding(1)]] ConstantBuffer<Camera> cam;
[[vk::binding(2)]] ConstantBuffer<Viewport> viewport;
[[vk::binding(3)]] Texture2D<float2> normals;
[[vk::binding(4)]] Texture2D<float4> base;
[[vk::binding(5)]] Texture2D<float4> mat;
[[vk::binding(6)]] Texture2D<float> depth;
[[vk::binding(7),vk::image_format("r11g11b10f")]] RWTexture2D<float3> diffuse;
[[vk::binding(8),vk::image_format("r11g11b10f")]] RWTexture2D<float3> specular;
[[vk::binding(9)]] RaytracingAccelerationStructure scene;
[[vk::binding(10)]] StructuredBuffer<float4> vertices;
#define BG3PT_ATLAS 11
#define BG3PT_ALPHA_BASE config.alphaBase
#include "opacity.hlsli"
struct Config {uint2 size;uint mode;uint alphaBase;};
[[vk::push_constant]] ConstantBuffer<Config> config;

[numthreads(8,8,1)]
void main(uint2 pixel:SV_DispatchThreadID) {
    if(any(pixel>=config.size))return;
    float2 uv=((pixel+0.5)/float2(config.size)-viewport.row[0].zw)/viewport.row[0].xy;
    float z=depth[pixel];
    float3 p=cameraRay(uv,world.row[7].xyz,world.row[8].xyz,world.row[9].xyz)*z;
    float3 n=normalize(inWorld(decodeNormal(normals[pixel]),world.row[3].xyz,world.row[4].xyz,world.row[5].xyz));
    float3 value=0;
    if(z>0 && z<0.99999){
        if(config.mode==1) {
            RayDesc ray;
            ray.Origin=0;
            ray.Direction=normalize(p);
            ray.TMin=cam.row[12].x;
            ray.TMax=cam.row[12].y;
            RayQuery<RAY_FLAG_NONE> q;
            q.TraceRayInline(scene,RAY_FLAG_NONE,255,ray);
            CHECK_CUTOUT(q,ray,config.size)
            float rel=(q.CommittedRayT()/max(1e-5,length(p)))-1;
            value=q.CommittedStatus()==COMMITTED_NOTHING?float3(1,0,0):
                abs(rel)<0.002?float3(0,0.65,0):
                rel<0?float3(0,0.05,1):float3(1,0.35,0);
        }
        if(config.mode==3)value=base[pixel].rgb;
        if(config.mode==4)value=n*0.5+0.5;
        if(config.mode==5){
            float3 l=normalize(world.row[0].xyz);
            RayDesc ray;
            ray.Origin=p+n*0.004;
            ray.Direction=l;
            ray.TMin=0.002;
            ray.TMax=300;
            RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> q;
            q.TraceRayInline(scene,RAY_FLAG_NONE,255,ray);
            CHECK_CUTOUT(q,ray,config.size)
            value=base[pixel].rgb*(q.CommittedStatus()==COMMITTED_NOTHING?max(0,dot(n,l)):0);
        }
    }
    diffuse[pixel]=0;
    specular[pixel]=value;
}
