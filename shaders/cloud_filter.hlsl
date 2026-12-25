// The cloud composite is premultiplied and quarter resolution. Filter
// incident radiance before upsampling, retaining each ray's own coverage.
// Neighbours come only from the completed, read-only path buffer.
#include "sampling.hlsli"
struct Filter { uint2 size; };
[[vk::push_constant]] ConstantBuffer<Filter> cfg;
[[vk::binding(0)]] StructuredBuffer<float> exposure;
[[vk::binding(1)]] StructuredBuffer<uint4> paths;
[[vk::binding(2),vk::image_format("rgba16f")]] RWTexture2D<float4> composite;

struct Weather {float4 row[16];};
[[vk::binding(3)]] ConstantBuffer<Weather> weather;
[[vk::binding(4)]] StructuredBuffer<uint> clearEnvironment;
[[vk::binding(5)]] Texture2D<float> farDepth;
#define BG3PT_CLOUD_SOURCE
#include "sky_scatter.hlsli"

float3 filterCloud(uint2 xy,float4 center) {
    if(center.a<0.00392)return center.rgb;
    float3 sum=center.rgb;
    float mass=center.a;
    [unroll]for(int y=-1;y<=1;++y) {
        [unroll]for(int x=-1;x<=1;++x) {
            int2 cell=int2(xy)+int2(x,y);
            if((x==0 && y==0)||any(cell<0)||any(cell>=int2(cfg.size)))continue;
            uint4 sample=paths[cell.y*cfg.size.x+cell.x];
            float alpha=((sample.z>>16)&255)/255.0;
            if(alpha>0){
                float weight=(x*y==0?0.65:0.4)/(1+40*sq(center.a-alpha));
                sum+=weight*unpackRGBE(sample.w)*exposure[0];
                mass+=weight*alpha;
            }
        }
    }
    return sum*(center.a/mass);
}

[numthreads(8,8,1)]
void main(uint2 xy:SV_DispatchThreadID) {
    if(any(xy>=cfg.size) || farDepth[xy]<0.99999)return;
    float4 center=composite[xy];
    float3 L=filterCloud(xy,center);
    // F + T[(1-a)B + aC]. The cloud-covered and GI paths have all
    // scattering orders already. Add the missing orders only to the
    // unobstructed part of the skydome, after filtering the cloud layer.
    float2 screen=((xy+0.5)/cfg.size-0.5)*float2(2,-2);
    float3 view=safeNormal(weather.row[3].xyz+screen.x*weather.row[0].xyz+screen.y*weather.row[1].xyz);
    float h=clamp(view.y*SKY_ANGLES-0.5,0,SKY_ANGLES-1);
    uint k=min(uint(h),SKY_ANGLES-2);
    float3 a=unpackRGBE(clearEnvironment[SKY_MULTIPLE+k]);
    float3 b=unpackRGBE(clearEnvironment[SKY_MULTIPLE+k+1]);
    L+=(1-center.a)*(lerp(a,b,h-k)+scatteredSun(view))*smoothstep(-0.02,0,view.y);
    composite[xy]=float4(clamp(L,0,63000),center.a);
}
