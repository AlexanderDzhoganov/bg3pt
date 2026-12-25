#ifndef BG3PT_SKY_SCATTER
#define BG3PT_SKY_SCATTER
// Local to the three clear-sky partitions. The first 8192 words hold
// the incident sky and 8192..8214 contain solar and air descriptors.
static const uint SKY_HEIGHTS=24;
static const uint SKY_ISOTROPIC=8224;
static const uint SKY_MULTIPLE=SKY_ISOTROPIC+3*SKY_HEIGHTS;
static const uint SKY_ANGLES=64;
static const uint SKY_HAZE=SKY_MULTIPLE+SKY_ANGLES;

#ifdef BG3PT_CLOUD_SOURCE
// Both the camera and escaping rays see this lobe. Occluders between
// the receiver and the sky still block the light along each sampled ray.
float3 scatteredSun(float3 view) {
    uint packed=clearEnvironment[SKY_HAZE];
    if(!packed)return 0;
    float3 axis=asfloat(uint3(clearEnvironment[SKY_HAZE+1],clearEnvironment[SKY_HAZE+2],
                               clearEnvironment[SKY_HAZE+3]));
    return unpackRGBE(packed)*max(0,1+dot(view,axis));
}
#endif
#endif
