#ifndef BG3PT_SKY_LAYOUT
#define BG3PT_SKY_LAYOUT
#include "atlas_layout.hlsli"
static const uint2 SKY_SIZE=uint2(128,64);
// One reserved material tile. The clear map is written before the cloud
// dispatch. The final environment and direct transmittance are disjoint.
static const uint SKY_START=MATERIAL_START+20*65536;
static const uint CLOUD_SHADOW=8192;
static const uint CLEAR_START=16384;
static const uint SOLAR_INDEX=8192; // relative to CLEAR_START
static const uint AIR_INDEX=SOLAR_INDEX+4;
static const uint CLOUD_SOLAR=AIR_INDEX+16;
// Three float4s in the unused space before CLOUD_FRONT, in sync with
// TextureCache::cutawayOffset. They are independent of cloud history.
static const uint CUTAWAY_START=SKY_START+32752;
// The remaining half of the sky tile holds the light in front of the
// cloud shell, its transmittance and the incident environment behind it.
static const uint CLOUD_FRONT=16384;
static const uint CLOUD_TRANSMISSION=CLOUD_FRONT+8192;
static const uint CLOUD_SKY=CLOUD_TRANSMISSION+8192;
static const uint SHADOW_WIDTH=64;
static const float SHADOW_SPAN=4096;
// The last 8K words hold one fine shadow grid and 256 material
// profiles of four float4 rows each.
static const uint NEAR_CLOUD_SHADOW=CLEAR_START+CLOUD_SKY+8192;
static const float NEAR_SHADOW_SPAN=256;
static const uint PROFILE_START=SKY_START+NEAR_CLOUD_SHADOW+SHADOW_WIDTH*SHADOW_WIDTH;
float2 shadowAnchor(float2 eye,float span){
    const float cell=span/SHADOW_WIDTH;
    return round(eye/cell)*cell;
}
// The unmodified field is retained when a late cloud dispatch makes
// shading use the previous frame. Never apply the mask twice.
static const uint RAW_CLOUD_SHADOW=CLOUD_SHADOW+SHADOW_WIDTH*SHADOW_WIDTH;
#endif
