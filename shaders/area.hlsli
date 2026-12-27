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
    return all(abs(world.row[15].xy-float2(350,600))<0.01) &&
           dot(world.row[0].xyz,float3(-0.072416,0.64550,-0.76032))>0.9999;
}
// The ruined landing in Grymforge is open to a deep cavern with no
// incoming skylight. The old irradiance probes provided nearly all the
// illumination across the chasm. Place two cool sources in the opening,
// one above the landing and a smaller warm source by the brazier.
float4 forgeSphere(uint i){
    if(i==0)return float4(-606,13,362,21);
    if(i==1)return float4(-617,12,354,13);
    if(i==2)return float4(-626,18,348,7.5);
    return float4(-623.4,17.4,344,3.8);
}
float3 forgeEmission(uint i){
    if(i==0)return float3(155,182,154);
    if(i==1)return float3(116,128,118);
    if(i==2)return float3(144,136,127);
    return float3(410,210,110);
}
bool inForge(){
    return world.row[15].x==0 && world.row[0].y>0.999 &&
           world.row[13].z>0.999 && all(world.row[11].rgb==0) &&
           all(abs(world.row[6].xyz-float3(-616,14,353))<128);
}
// Luminous caps and the cool light spilling from the upper cavern.
// These sources stay in the same place during dialogue and exploration.
static const float3 colonyCentre=float3(99,44,-113);
bool inColony(){
    return world.row[15].x==0 && all(abs(world.row[6].xyz-colonyCentre)<56) &&
           dot(world.row[0].xyz,float3(-.556,.469,-.686))>.999 &&
           all(abs(world.row[10].rgb-float3(8.23,8.62,10.7))<.2);
}
float4 colonySphere(uint i){
    if(i==0)return float4(89.2,46.6,-112.2,2.4);
    if(i==1)return float4(90,46.1,-120,3.8);
    if(i==2)return float4(111,42,-126,11);
    return float4(102.25,45.55,-108.9,1.76);
}
float3 colonyEmission(uint i){
    if(i==0)return float3(360,1390,2800);
    if(i==1)return float3(440,210,135);
    if(i==2)return float3(37,52,80);
    return float3(918,945,1220);
}
Lobes areaLighting(Surface s,bool medium,float3 forward,float g,inout uint rng,bool secondary=false) {
    Lobes dark=(Lobes)0;
    if(standardResolve || params.mode==10 || !((params.flags>>10)&0xfffffu))return dark;
    bool forge=inForge(),colony=inColony();
    if(!forge && !colony && !inMenuSet())return dark;
    float zone=1;
    if(forge){
        // Taper by distance in world space so turning the camera cannot
        // brighten the next hall. Fade out before leaving the CPU bounds.
        float3 eye=world.row[6].xyz-float3(-616,14,353);
        zone=(1-smoothstep(40,65,length(eye+s.p)))*(1-smoothstep(96,126,length(eye)));
        if(zone<=0)return dark;
    }
    if(colony){
        float3 eye=world.row[6].xyz-colonyCentre;
        zone=(1-smoothstep(20,40,length(eye+s.p)))*(1-smoothstep(44,55,length(eye)));
        if(zone<=0)return dark;
    }
    AreaSample sample=(AreaSample)0;
    sample.stream.mass=1;
    // Diffuse and volume proposals use the lights' solid angles.
    // GGX uses its own visible-normal proposal. A narrow, bright
    // reflection then has finite sample weights even at grazing angles.
    float3 specL=0,specValue=0;
#ifdef BG3PT_FIBER
    if(!secondary && !medium && s.kind==5){
        float pdf;
        specL=sampleFiber(s,random2(rng),random01(rng),pdf);
        specValue=fiberResponse(s,specL).specular/max(1e-9,pdf);
    }else
#endif
    if(!secondary && !medium && dot(s.n,s.v)>0){
        specL=ggxDirection(s,random2(rng));
        specValue=bsdf(s,specL).specular/max(1e-9,ggxDensity(s,specL));
    }
    float3 blue=max(0,world.row[23].rgb)*world.row[15].y;
    float sum=0;
    float4 selected=0;
    float3 radiance=0;
    [loop] for(uint j=0;j<4;++j){
        // Link the hair light to character fibers. Skin, fabric and the
        // ground are lit by the other spheres and game emitters.
        if(colony && j==3 && (medium || s.channel!=3 || s.kind!=5))continue;
        float gain=((params.flags>>(10+5*j))&31)*0.125;
        if(!gain)continue;
        // The blue spheres replace diffuse fill on the cave walls. A
        // full-strength contribution in the air washes out the arch.
        // Match the separate volume gain used by the local emitters.
        if(medium && !forge && !colony)gain*=j==3?0.75:0.25;
        float4 sphere=forge?forgeSphere(j):(colony?colonySphere(j):menuSphere(j));
        float3 delta=sphere.xyz-world.row[6].xyz-s.p;
        float3 L=forge?forgeEmission(j)*zone:colony?colonyEmission(j)*zone:
                 (j==3?float3(420,135,35):blue*float3(0.65,0.82,1.25));
        L*=max(0,exposure[0])*gain;
        if(secondary){
            // Pick one sphere by power and projected area before evaluating
            // the rough secondary BSDF. Store L divided by its relative
            // weight so the final sum accounts for the selection PDF.
            float r2=sphere.w*sphere.w;
            float w=luminance(L)*r2/max(r2,dot(delta,delta));
            sum+=w;
            if(w>0 && random01(rng)*sum<w){
                selected=float4(delta,sphere.w);
                radiance=L/w;
            }
            continue;
        }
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
    if(secondary && sum>0){
        float omega;
        float3 l=cone(selected.xyz,selected.w,random2(rng),omega);
        areaProposal(sample,selected.xyz,selected.w,radiance*(sum*omega),l,bsdf(s,l),rng);
    }
    float weight=finalize(sample.stream);
    if(weight<=0)return dark;
    return weighted(sample.light,weight*localVisibility(s,sample.l,sample.distance));
}
#endif
