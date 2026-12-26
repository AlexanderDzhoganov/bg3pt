#ifndef BG3PT_DAYLIGHT
#define BG3PT_DAYLIGHT
#include "sky_layout.hlsli"
uint skyIndex(float3 direction) {
    float2 uv=float2(frac(atan2(direction.z,direction.x)*(0.5*INV_PI)),saturate(direction.y));
    uint2 xy=min(SKY_SIZE-1,uint2(uv*SKY_SIZE));
    return xy.y*SKY_SIZE.x+xy.x;
}
float3 skyDirection(float2 uv){
    float sine,cosine;
    sincos(2*PI*uv.x,sine,cosine);
    float r=sqrt(saturate(1-uv.y*uv.y));
    return float3(r*cosine,uv.y,r*sine);
}
float3 defaultSun(){
    float3 rgb=world.row[1].rgb;
    // Outdoor levels may encode the solar irradiance and tint separately.
    // Approximate atmospheric extinction from elevation for these levels.
    if(world.row[15].x>0 && world.row[23].w==0){
        float elevation=world.row[0].y;
        float3 opticalDepth=float3(0.135,0.23,0.45);
        float3 attenuation=exp(-opticalDepth/max(0.06,elevation));
        rgb=world.row[23].rgb*(world.row[15].y*saturate(elevation*25+0.35))*attenuation;
    }
    return max(0,rgb)*exposure[0];
}
// Lighting block byte offset 216. Offset 224 begins a separate
// direction vector and can change as the time of day changes.
float skyBlend(){return saturate(world.row[13].z);}
float3 clearSky(float3 direction) {
    // Primary sky layers are emission. These same authored colours drive
    // escaping paths. Use the layer intensity for texture-driven skies.
    // The solar disk belongs to the directional stratum, outside the sky.
    float3 a=world.row[10].rgb, b=world.row[11].rgb;
    if(world.row[12].x==1)a=world.row[12].y;
    if(world.row[12].w==1)b=world.row[13].x;
    float3 background=max(0,lerp(a,b,skyBlend()));
    float atmosphere=world.row[15].x;
    if(atmosphere>0) {
        float elevation=max(0.08,direction.y);
        float3 transmission=exp(-float3(0.11,0.19,0.37)/elevation);
        float mu=dot(direction,world.row[24].xyz);
        float rayleigh=0.596831*(1+mu*mu);
        float daylight=saturate(world.row[24].y*4+0.12);
        float3 scatter=daylight*atmosphere*(rayleigh+0.4*pow(saturate(mu),10));
        background=lerp(scatter,background,transmission);
    }
    return background*exposure[0]*smoothstep(-0.15,0.12,direction.y);
}
#endif
