#ifndef BG3PT_SOURCES
#define BG3PT_SOURCES
struct ClusterParameters {float4 row[32];};
struct Light {
    float4 position;
    float4 radiance;
    float4 axis;
    float exposure,falloff,bias;
    uint mask;
    uint shadowFlags;float shadowWeight;uint2 reserved;
};
struct Projector {
    float3 radiance; uint flags;
    float4 depthFade;
    float2 edge; uint channels;float shadowWeight;
    float4 rowX,rowY,rowZ;
    float3 extent; uint shadowFlags;
    float3 direction;float medium;
};

// One packed count followed by at most 31 source indices per cell.
static const uint BOUNCE_WORDS=32;
static const uint BOUNCE_CELLS=16*16*16;

// The fourth word identifies our list and the set of light slots it
// contains. Compare all slots, including the ones with zero contribution.
// Positions are camera relative. Quantise them in world space so a dolly
// leaves the list unchanged. Flickering lights can change power each frame.
static const uint EMITTER_GRID=0x50540000u;
bool ownGrid(uint tag) {return (tag&0xffff0000u)==EMITTER_GRID;}
uint emitterIdentity(uint slot,Light l,float3 origin) {
    uint3 pos=asuint(int3(round((l.position.xyz+origin)*8)));
    uint state=pos.x*137u+pos.y*61u+pos.z*257u+asuint(l.position.w)+l.mask;
    return (state+slot*193u)*31u+uint(any(l.radiance.xyz>0));
}
uint emitterIdentity(uint slot,Projector p) {
    uint3 axis=asuint(int3(round(64*p.direction)));
    uint state=axis.x*137u+axis.y*61u+axis.z*257u+p.flags*7u+p.channels;
    return (state+slot*193u)*31u+uint(any(p.radiance>0));
}
uint listIdentity(uint points,uint spots,uint projections) {
    return points+spots*4099u+projections*65537u;
}
uint addEmitter(uint tag,uint state) {return (tag^state)*16777619u;}
#endif
