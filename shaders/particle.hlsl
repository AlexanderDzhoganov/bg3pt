// BG3 samples the replaced scattering grid up to its last depth slice.
// Re-evaluate the incident field at the particle beyond that range.
#define BG3PT_ATLAS 7,7
#define BG3PT_FORWARD 1
#include "gi.hlsli"
#include "bounce.hlsli"
#include "medium.hlsli"
[[vk::binding(5,7)]] StructuredBuffer<PackedGI> giEven;
[[vk::binding(6,7)]] StructuredBuffer<PackedGI> giOdd;

float3 distantScattering(Surface s,uint2 pixel,float3 axis,float g,inout uint rng) {
    // Surface proposals do not cover the whole sphere. Keep a phase
    // proposal everywhere and share weight only on the common hemisphere.
    float3 l=samplePhase(axis,g,random2(rng));
    Path fresh=tracePath(s,l,rng);
    uint index=tileIndex(tileOf(pixel));
    PackedGI other;
    if(params.frame&1)other=giOdd[index];else other=giEven[index];
    float W=f16tof32(other.b.y&65535);
    if(W<=0)return fresh.radiance;
    Path old=unpackGI(other);
    Connection c=connect(s,old);
    float3 n=unpackOct(other.b.z>>16);
    if(c.jacobian<0.18 || c.jacobian>5.5 || dot(n,c.direction)<=0)return fresh.radiance;
    float3 value=fresh.radiance*(dot(n,l)>0?0.5:1);
    float3 proposal=old.radiance*(0.5*W*c.jacobian*phase(c.direction,axis,g));
    Stream r=(Stream)0;
    r.mass=1;
    r.selectedTarget=r.sum=luminance(value);
    float t=luminance(proposal);
    if(choose(r,t,t,0,rng)){
        if(!visibleConnection(s,old,c))return 0;
        value=proposal;
    }
    return value*finalize(r);
}
float3 main(float3 position:TEXCOORD0,float anisotropy:TEXCOORD1):SV_Target {
    if(params.mode==14)return 0;
    float3 axis=safeNormal(position);
    Surface s=(Surface)0;
    s.channel=32;
    s.depth=viewDepth(position);
    s.p=position;
    uint2 pixel;
    if(!project(s.p,pixel))return 0;
    uint rng=hash32(pixel.x+pixel.y*params.size.x+hash32(params.frame+3317));
    float g=clamp(anisotropy,-0.95,0.95);
    float3 L=0;
    if(params.mode!=7){
        Incident sun=incidentAt(s,SUN);
        if(any(sun.radiance>0) && unblocked(s,sun.l,sun.distance,true))
            L=sun.radiance*phase(sun.l,axis,g);
        L+=areaLighting(s,true,axis,g,rng).diffuse;
        L+=localScattering(s,cellAt(pixel,s.depth),axis,g,0.25,rng);
    }
    if(params.mode!=6)L+=distantScattering(s,pixel,axis,g,rng);
    return all(isfinite(L))?clamp(L,0,64000):0;
}
