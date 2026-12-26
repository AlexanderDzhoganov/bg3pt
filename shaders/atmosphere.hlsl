#include "sampling.hlsli"
#include "view.hlsli"

struct Options {uint layers;};
[[vk::push_constant]] ConstantBuffer<Options> options;
[[vk::binding(0)]] ConstantBuffer<Lighting> world;
#include "sky_scatter.hlsli"
[[vk::binding(2)]] StructuredBuffer<float> exposure;
[[vk::binding(3)]] Texture2D<float4> backdropA;
[[vk::binding(4)]] Texture2D<float4> backdropB;
[[vk::binding(5)]] SamplerState longitude;
[[vk::binding(6)]] RWStructuredBuffer<uint> environment;
struct Weather {float4 row[16];};
[[vk::binding(7)]] ConstantBuffer<Weather> weather;

#define BG3PT_SCATTER_SKY
#include "optics.hlsli"
#include "daylight.hlsli"

#include "layers.hlsli"

[numthreads(8,8,1)]
void main(uint2 xy:SV_DispatchThreadID) {
    if(any(xy>=SKY_SIZE))return;
    float3 view=skyDirection((xy+0.5)/SKY_SIZE);
    bool active=airActive();
    float3 eye=observer();
    float r=length(eye);
    float3 sun=safeNormal(world.row[24].xyz);
    float3 radiance=sourceLayers(view,options.layers);
    float3 upper=radiance,front=0,T=1,multiple=0;
    // The weather shell is in scene metres. Its radius and the atmosphere
    // radius differ. Use the authored length scale to place the interface.
    float height=max(0,weather.row[14].x*air.shell.w);
    if(active) {
        float d=airDistance(r,eye,view);
        if(height>0 && weather.row[6].y>0 && weather.row[14].y>weather.row[14].x) {
            float h=min(air.shell.y,air.shell.x+height);
            float across=max(0,(h-r)*(h+r));
            float cosine=dot(view,eye);
            float split=clamp(sqrt(cosine*cosine+across)-cosine,0,d);
            AirPath path=integrateAir(eye,view,sun,split);
            AirPath sky=integrateAir(eye+split*view,view,sun,d-split);
            T=path.T;
            front=path.L;
            upper=sky.L+sky.T*radiance;
            radiance=front+T*upper;
            multiple=path.multiple+T*sky.multiple;
        }else{
            AirPath path=integrateAir(eye,view,sun,d);
            radiance=path.L+path.T*radiance;
            multiple=path.multiple;
            upper=radiance;
        }
    }
    uint cell=xy.y*SKY_SIZE.x+xy.x;
    float3 value=radiance*exposure[0];
    environment[cell]=packRGBE(all(isfinite(value))?value:0);
    environment[CLOUD_FRONT+cell]=packRGBE(front*exposure[0]);
    environment[CLOUD_TRANSMISSION+cell]=packRGBE(T);
    environment[CLOUD_SKY+cell]=packRGBE(upper*exposure[0]);
    // The primary skydome uses only the single-scattering integral.
    // Feed the isotropic remainder to the clear fraction of each sky ray.
    if(!xy.x)environment[SKY_MULTIPLE+xy.y]=packRGBE(multiple*exposure[0]);
    if(all(xy==0)){
        float3 power=defaultSun();
        float3 clearT=1;
        if(active && world.row[23].w==0){
            clearT=towardsSun(r,dot(eye,sun));
            power=clearT*max(0,world.row[23].rgb*world.row[15].y)*exposure[0];
        }
        power=all(isfinite(power))?power:0;
        // A thin scattering layer above the clouds redistributes a share
        // of the daylight beam into the upper hemisphere. On open level
        // ground, integral((1+g*dot(l,s))*l.y) = pi*(1+2*g*s.y/3).
        // Subtract the same projected irradiance from the beam. Leave
        // scenes with a separate directional source or no daylight alone.
        // A grey share turns the blue sky into the colour of the low
        // sun. Scale by the fraction removed along this solar column,
        // conserving the projected energy separately at each wavelength.
        float strength=world.row[15].w>0 && sun.y>0 ? (options.layers>>8)*0.01:0;
        float3 share=strength*saturate(1-clearT);
        float3 axis=sun*clamp(air.extinction.w,0,0.9);
        float3 scattered=power*(share*saturate(sun.y)*INV_PI/(1+axis.y*(2.0/3.0)));
        environment[SKY_HAZE]=any(share>0)?packRGBE(scattered):0;
        [unroll] for(uint j=0;j<3;++j)environment[SKY_HAZE+1+j]=asuint(axis[j]);
        power*=1-share;
        environment[SOLAR_INDEX]=asuint(power.x);
        environment[SOLAR_INDEX+1]=asuint(power.y);
        environment[SOLAR_INDEX+2]=asuint(power.z);
        float3 cloudPower=power;
        // Fixed lights store their intensity in RGB instead of a scalar.
        float beam=world.row[15].x>0 && world.row[23].w==0 ? world.row[15].y :
            max(world.row[1].x,max(world.row[1].y,world.row[1].z));
        if(active && world.row[23].w==0 && height>0) {
            float altitude=clamp(air.shell.x+height,r,air.shell.y);
            float radial=dot(safeNormal(eye),sun)*altitude;
            // The weather shell has its own incident solar colour.
            // Applying the surface light tint at altitude as well makes
            // nominally white water droplets look like amber dust.
            float3 tint=weather.row[5].rgb;
            if(!any(tint>0))tint=world.row[23].rgb;
            float3 source=towardsSun(altitude,radial)*max(0,tint*world.row[15].y)*(1-share);
            cloudPower=source*exposure[0];
            // An atmospheric sun can supply a separate unit-luminance
            // directional tint. With this source, limit the irradiance on
            // the horizontal cloud layer after extinction. Keep the scalar
            // calibration when the tint is absent and blend during fades.
            float horizontal=saturate(sun.y)*luminance(source);
            beam=lerp(beam,horizontal,saturate(luminance(world.row[1].rgb)));
        }
        // Map weather brightness to the irradiance of an equally bright
        // diffuse hemisphere. A common scale preserves the beam tint and
        // the angular distribution for both scattering events.
        if(weather.row[6].y>0 && beam>0)
            cloudPower*=saturate(weather.row[6].y/(INV_PI*beam));
        environment[CLOUD_SOLAR]=asuint(cloudPower.x);
        environment[CLOUD_SOLAR+1]=asuint(cloudPower.y);
        environment[CLOUD_SOLAR+2]=asuint(cloudPower.z);
        // Share the live air profile with camera paths. The solar
        // irradiance for scattering has a separate authored scale.
        float3 incident=active?(world.row[23].w==0 ? clearT:towardsSun(r,dot(eye,sun)))*(world.row[15].x*10*exposure[0]):0;
        float4 data[4]={float4(incident,active?r-air.shell.x:-1),air.molecules,air.aerosols,air.extinction};
        [unroll] for(uint j=0;j<4;++j)
            [unroll] for(uint k=0;k<4;++k)environment[AIR_INDEX+4*j+k]=asuint(data[j][k]);
    }
}
