// Primary sky rays use the original skydome vertex directions and source
// images. No pre-integrated game scattering LUT or irradiance is sampled.
#include "sampling.hlsli"
#include "view.hlsli"
#define BG3PT_SKY_PIXEL
#define SOLAR_STEPS 5
#define VIEW_STEPS 10
[[vk::constant_id(0)]] const uint emissionOnly=0;
[[vk::binding(1,0)]] ConstantBuffer<Lighting> world;
[[vk::binding(0,2)]] StructuredBuffer<float> exposure;
[[vk::binding(1,2)]] Texture2D<float4> backdropA;
[[vk::binding(2,2)]] Texture2D<float4> backdropB;
[[vk::binding(3,2)]] SamplerState longitude;
#include "optics.hlsli"

#include "daylight.hlsli"
#include "layers.hlsli"

#ifdef BG3PT_CELESTIAL
struct Body {float4 position,colour,details,falloff,tint,ring;};
[[vk::binding(0,1)]] SamplerState surfaceSampler;
[[vk::binding(1,1)]] ConstantBuffer<Body> body;
[[vk::binding(2,1)]] Texture2D<float4> rock;
[[vk::binding(3,1)]] Texture2D<float4> relief;
[[vk::binding(4,1)]] Texture2D<float4> halo;
[[vk::binding(5,1)]] Texture2D<float4> veil;
float3 celestial(float3 view,float3 sun,float3 background){
    // Solve the apparent disk in angular coordinates, independent of the
    // camera translation. Its textured surface sees the same sun as BG3PT.
    float3 axis=safeNormal(body.position.xyz);
    float radius=body.colour.w/max(1e-5,body.position.w);
    if(!(radius>0 && radius<1) || dot(view,axis)<=0)return background;
    float3 east=safeNormal(cross(abs(axis.y)<0.999?float3(0,1,0):float3(1,0,0),axis));
    float3 up=cross(axis,east);
    float2 xy=float2(dot(view,east),dot(view,up))/radius;
    float r2=dot(xy,xy);
    if(r2<1){
        float3 n=safeNormal(xy.x*east+xy.y*up-sqrt(1-r2)*axis);
        float2 uv=float2(0.5+atan2(n.z,n.x)*(0.5*INV_PI),acos(clamp(n.y,-1,1))*INV_PI);
        float3 albedo=rock.SampleLevel(surfaceSampler,uv,0).rgb*body.colour.rgb;
        float3 tangent=safeNormal(cross(float3(0,1,0),n));
        float3 normal=relief.SampleLevel(surfaceSampler,uv,0).rgb;
        float2 slope=normal.xy*2-1;
        float3 detail=safeNormal(normal.z*n+tangent*slope.x+cross(n,tangent)*slope.y);
        return max(0,albedo)*saturate(dot(detail,sun));
    }
    float width=body.ring.y;
    if(width>0 && r2<width*width*2){
        float2 rot=body.ring.zw;
        float2 uv=0.5+0.5*float2(dot(xy,rot),dot(xy,float2(-rot.y,rot.x)))/width;
        if(all(uv>=0)&&all(uv<=1)){
            float4 a=halo.SampleLevel(surfaceSampler,uv,0);
            float4 b=veil.SampleLevel(surfaceSampler,uv,0);
            background=lerp(background,body.colour.rgb*max(0,a.rgb+b.rgb),saturate(a.a+b.a));
        }
    }
    return background;
}
#endif

[earlydepthstencil]
float4 main([[vk::location(0)]] float3 ray:TEXCOORD0):SV_Target0 {
    float3 view=safeNormal(ray);
    float3 value=sourceLayers(view,3);
    if(!emissionOnly){
        float3 sun=safeNormal(world.row[24].xyz);
#ifdef BG3PT_CELESTIAL
        value=celestial(view,sun,value);
#endif
        if(airActive()){
            // The solar disc is visible to the camera. It is excluded from
            // the GI environment because DI samples it separately.
            const float radius=0.00465;
            float chord=length(view-sun);
            float coverage=1-smoothstep(radius-0.0004,radius+0.0004,chord);
            if(coverage>0 && sun.y>0)
                value+=coverage*max(0,world.row[23].rgb*world.row[15].y)*10;
            float3 eye=observer();
            value=integratedSky(length(eye),eye,view,sun,value);
        }
    }
    float3 L=value*exposure[0];
    return float4(all(isfinite(L))?clamp(L,0,64000):0,1);
}
