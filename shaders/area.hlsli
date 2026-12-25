#ifndef BG3PT_AREA
#define BG3PT_AREA
#include "direction.hlsli"

// Uniformly emissive spheres, without absorption. A proposal from the
// subtended cone accounts for distance through solid angle. Integrate
// emission over the chord, using one uniform point for visibility.
struct AreaSample {
    Stream stream;
    float3 l;
    float distance;
    Lobes light;
};
float3 cone(float3 delta,float radius,float2 u,out float omega){
    float d2=dot(delta,delta);
    float k=saturate(radius*radius/max(1e-10,d2));
    float range=d2<radius*radius?2:k/(1+sqrt(1-k));
    omega=2*PI*range;
    float z=1-u.y*range;
    float3 axis=d2>1e-10?delta*rsqrt(d2):float3(0,1,0);
    return tangentSample(axis,float3(uniformDisk(float2(u.x,max(0,1-z*z))),z));
}
void areaProposal(inout AreaSample r,float3 delta,float radius,float3 power,
                  float3 l,Lobes response,inout uint rng){
    float axis=dot(delta,l);
    float3 miss=delta-axis*l;
    float h=sqrt(max(0,radius*radius-dot(miss,miss)));
    float a=max(0,axis-h),b=axis+h;
    if(b<=a)return;
    Lobes value=weighted(response,power*((b-a)/(2*radius)));
    float t=luminance(total(value));
    if(choose(r.stream,t,t,0,rng)){
        r.l=l;
        r.light=value;
        r.distance=lerp(a,b,random01(rng));
    }
}

// The title set loses its blue cave illumination and the warm light
// through the arch when the baked irradiance field is removed. Stage
// four soft sources in level coordinates. Their extent, position and
// colour stay fixed through the opening camera move and the idle loop.
float4 menuSphere(uint i){
    if(i==0)return float4(998,-136,-1081,5);
    if(i==1)return float4(977,-109,-1087,14);
    if(i==2)return float4(940,-113,-1086,21);
    return float4(970,-133,-1076,8);
}
bool inMenuSet(){
    return params.mode!=10 && ((params.flags>>10)&0xfffffu)!=0 &&
           all(abs(world.row[15].xy-float2(350,600))<0.01) &&
           dot(world.row[0].xyz,float3(-0.072416,0.64550,-0.76032))>0.9999;
}
Lobes menuLighting(Surface s,bool medium,float3 forward,float g,inout uint rng) {
    Lobes dark=(Lobes)0;
    if(!inMenuSet())return dark;
    AreaSample sample=(AreaSample)0;
    sample.stream.mass=1;
    // Diffuse and volume proposals use the lights' solid angles.
    // GGX uses its own visible-normal proposal. A narrow, bright
    // reflection then has finite sample weights even at grazing angles.
    float3 specL=0,specValue=0;
    if(!medium && dot(s.n,s.v)>0){
        specL=ggxDirection(s,random2(rng));
        specValue=bsdf(s,specL).specular/max(1e-9,ggxDensity(s,specL));
    }
    float3 blue=max(0,world.row[23].rgb)*world.row[15].y;
    [loop] for(uint j=0;j<4;++j){
        float gain=((params.flags>>(10+5*j))&31)*0.125;
        if(!gain)continue;
        float4 sphere=menuSphere(j);
        float3 delta=sphere.xyz-world.row[6].xyz-s.p;
        float3 L=j==3?float3(420,135,35):blue*float3(0.65,0.82,1.25);
        L*=max(0,exposure[0])*gain;
        float omega;
        float3 l=cone(delta,sphere.w,random2(rng),omega);
        Lobes response=(Lobes)0;
        response.diffuse=medium?phase(l,forward,g):bsdf(s,l).diffuse;
        areaProposal(sample,delta,sphere.w,L*omega,l,response,rng);
        if(!medium && any(specValue>0)){
            response.diffuse=0;
            response.specular=specValue;
            areaProposal(sample,delta,sphere.w,L,specL,response,rng);
        }
    }
    float weight=finalize(sample.stream);
    if(weight<=0 || !unblocked(s,sample.l,sample.distance))return dark;
    return weighted(sample.light,weight);
}
#endif
