// Integrate clear air along perspective camera rays. This is separate
// from authored fog volumes. Each workgroup handles two adjacent rays.
// The first half of the 3D image holds accumulated radiance, the second
// half holds RGB transmittance. Layer zero is the eye.
#define BG3PT_ATLAS 16
#include "lights.hlsli"
[[vk::binding(17),vk::image_format("rgba16f")]] RWTexture3D<float4> field;

float4 airRow(uint i){
    uint j=SKY_START+CLEAR_START+AIR_INDEX+4*i;
    return asfloat(uint4(materialAtlas[j],materialAtlas[j+1],materialAtlas[j+2],materialAtlas[j+3]));
}
float3 phaseScatter(float mu,float3 rayleigh,float3 mie) {
    float g=clamp(airRow(3).w,-0.95,0.95);
    float den=max(0.001,1+g*g-2*g*mu);
    float molecular=(3.0/16.0)*INV_PI*(1+mu*mu);
    float aerosol=(0.25*INV_PI)*(1-g*g)*rsqrt(den)/den;
    return rayleigh*molecular+mie*aerosol;
}
// Two uniform upper hemisphere proposals. Select by the local scattering
// target and spend a visibility ray only on the chosen environment path.
float3 skyScatter(Surface s,float3 view,float3 rayleigh,float3 mie,inout uint rng){
    Stream r=(Stream)0;
    float3 picked=0,light=0;
    [unroll]for(uint j=0;j<2;++j){
        float3 l=skyDirection(random2(rng));
        float3 v=skyRadiance(l)*phaseScatter(dot(view,l),rayleigh,mie);
        float t=luminance(v);
        if(choose(r,t,t*(2*PI),1,rng)){picked=l;light=v;}
    }
    if(r.sum<=0)return 0;
    if(!unblocked(s,picked,500))return 0;
    return light*finalize(r);
}
groupshared float3 accumulated[64];
groupshared float3 transmission[64];

[numthreads(32,2,1)]
void main(uint3 group:SV_GroupID,uint3 lane:SV_GroupThreadID,uint idx:SV_GroupIndex) {
    uint2 xy=uint2(group.x*2+lane.y,group.y);
    uint k=lane.x;
    float4 incident=airRow(0);
    float3 value=0,T=1;
    if(k>0 && incident.w>=0 && params.mode!=14){
        float4 molecules=airRow(1),aerosols=airRow(2);
        float3 extinction=airRow(3).rgb;
        float3 ray=cameraRay((xy+0.5)/float2(64,36),world.row[7].xyz,world.row[8].xyz,world.row[9].xyz);
        float3 view=safeNormal(ray);
        float u=k/31.0,v=(k-1)/31.0;
        float lo=v*v*v,hi=u*u*u;
        float segment=length(ray)*(hi-lo);
        Surface s=(Surface)0;
        s.p=ray*(0.5*(lo+hi));
        float h=max(0,incident.w+s.p.y);
        float2 column=segment*exp(-h/float2(molecules.x,aerosols.x));
        float3 R=column.x*molecules.yzw,M=column.y*aerosols.yzw;
        float3 tau=R+column.y*extinction;
        T=exp(-tau);
        if(params.mode!=7 && any(incident.rgb>0)){
            float3 sun=safeNormal(world.row[24].xyz);
            if(unblocked(s,sun,700,true))
                value+=phaseScatter(dot(view,sun),R,M)*incident.rgb*cloudShadow(s.p);
        }
        if(params.mode!=6) {
            uint rng=hash32(xy.x+64*xy.y+64*36*k+hash32(params.frame+173));
            value+=skyScatter(s,view,R,M,rng);
        }
        value*=min(1,(1-T)/max(tau,1e-8));
    }
    // Inclusive front-to-back composition. The binary operation on two
    // adjacent intervals is (L1+T1*L2, T1*T2). It is associative, so the
    // same input rays produce a 32-slice prefix in five parallel steps.
    [unroll]for(uint offset=1;offset<32;offset*=2){
        accumulated[idx]=value;
        transmission[idx]=T;
        GroupMemoryBarrierWithGroupSync();
        if(k>=offset){
            value=accumulated[idx-offset]+transmission[idx-offset]*value;
            T*=transmission[idx-offset];
        }
        GroupMemoryBarrierWithGroupSync();
    }
    field[uint3(xy,k)]=float4(all(isfinite(value))?clamp(value,0,64000):0,1);
    field[uint3(xy,k+32)]=float4(all(isfinite(T))?saturate(T):1,1);
}
