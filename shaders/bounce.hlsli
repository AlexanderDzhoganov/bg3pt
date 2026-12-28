#ifndef BG3PT_BOUNCE
#define BG3PT_BOUNCE
#include "direction.hlsli"

// Evaluate a finite hit using the material at the hit point. An off-screen
// point can be lit by emitters in any cluster, even if its projection lands
// on a dark edge pixel.
float3 shadeVertex(float3 position,Hit hit,float3 incoming,out Surface bounce,out uint lamp,inout uint rng) {
    uint2 pixel;
    bool onscreen;
    float z=viewDepth(position);
    bool mapped=visibleEndpoint(position,z,pixel,onscreen);
    bounce=(Surface)0;
    bounce.diffuse=float3(0.33,0.30,0.27);
    bounce.f0=0.035;
    bounce.rough=0.75;
    bounce.n=hit.normal;
#if defined(BG3PT_FORWARD) || defined(BG3PT_VOLUME_PROPOSAL)
    mapped=false;
#endif
    if(!mapped){
        if(asuint(vertices[hit.index*3].w)==BLACK_BLOCKER)bounce.kind=1;
        uint t=texelAt(hit.index,hit.bary);
        if(t!=0xffffffffu)bounce.diffuse=texelColor(t);
    }
#if !defined(BG3PT_FORWARD) && !defined(BG3PT_VOLUME_PROPOSAL)
    if(mapped){
        Surface g=surfaceAt(pixel);
        bounce.diffuse=g.diffuse;
        bounce.f0=g.f0;
        bounce.rough=max(0.42,g.rough);
        bounce.kind=g.kind;
#ifdef BG3PT_FIBER
        bounce.fiber=g.fiber;
        bounce.scatter=g.scatter;
#endif
        bounce.channel=g.channel;
        if(dot(g.n,hit.normal)>0.42)bounce.n=g.n;
    }
#endif
    bounce.v=-incoming;
    bounce.p=position;
    bounce.depth=z;
    Cell c=cellAt(pixel,max(0.001,z));
    if(!onscreen || c.first==3)c=offscreenCell(c,position);
    float3 result=0;
    lamp=0;
    if(bounce.kind!=1){
        DI direct=initialDI(bounce,c,2,rng);
        lamp=lampSlot(direct.key);
        result=total(shadeDI(bounce,direct,rng,true));
    }
#if !defined(BG3PT_FORWARD) && !defined(BG3PT_VOLUME_PROPOSAL)
    if(mapped && (params.flags&2)) {
        float3 light=emission[pixel];
        if(all(isfinite(light)))result+=light;
    }
#endif
    return result;
}
struct Continuation {
    float3 origin,direction,weight;
};
bool sampleContinuation(Surface bounce,inout uint rng,float importance,out Continuation ray) {
    ray=(Continuation)0;
    // Diffuse continuation at the second vertex. In this cosine-weighted
    // proposal the cosine and 1/pi cancel the pdf. A finite third vertex
    // receives direct illumination and emission, never an ambient constant.
    if((params.flags&4) && bounce.kind!=1 && any(bounce.diffuse>0)){
        float3 albedo=bounce.diffuse*(1-bounce.f0);
        // Keep the first hit and its direct estimate in every path. Thin
        // only the diffuse continuation, without consulting the sampled
        // direction, and compensate surviving paths by their probability.
        float survive=1;
#ifndef BG3PT_TRANSPORT
        if(params.flags&16){
            survive=max(0.1,importance*clamp(1.5*max(albedo.x,max(albedo.y,albedo.z)),0.25,1));
            if(random01(rng)>=survive)return false;
        }
#endif
        float2 u=random2(rng);
        float back=backProbability(bounce);
        bool transmitted=false;
        if(back>0)transmitted=random01(rng)<back;
        float3 l=tangentSample(transmitted?-bounce.n:bounce.n,float3(uniformDisk(u),sqrt(1-u.y)));
#ifdef BG3PT_FIBER
        float fiberPdf=1;
        if(bounce.kind==5)l=sampleFiber(bounce,u,random01(rng),fiberPdf);
#endif
        float response=diffuseResponse(bounce.rough,max(0.035,dot(bounce.n,bounce.v)),
                                       saturate(dot(l,bounce.n)),saturate(0.5+0.5*dot(l,bounce.v)));
        if(transmitted){
            albedo*=throughSheet(bounce);
            response=rcp(max(1e-6,back));
        }else response/=1-back;
#ifdef BG3PT_FIBER
        if(bounce.kind==5){
            albedo=fiberResponse(bounce,l).diffuse;
            response=rcp(fiberPdf);
        }
#endif
        ray.origin=pathOrigin(bounce,l);
        ray.direction=l;
        ray.weight=albedo*(response/survive);
        return true;
    }
    return false;
}
float3 shadeContinuation(Continuation ray,inout uint lamps,inout uint rng) {
    float3 l=ray.direction;
    Hit h=intersect(ray.origin,l,350);
    if(h.index==INVALID)return ray.weight*skyRadiance(l);
    Surface third;
    uint thirdLamp;
    float3 L=shadeVertex(ray.origin+l*h.distance,h,l,third,thirdLamp,rng);
    lamps|=thirdLamp<<10;
    return ray.weight*L;
}
Path traceVertex(Surface s,float3 l,inout uint rng,out Surface bounce) {
    float3 origin=pathOrigin(s,l);
    // A cut trunk can be inside the complete tree used for shadows.
    // Let the first bounce out. Other instances override this flag.
    Hit h=intersect(origin,l,350,RAY_FLAG_CULL_BACK_FACING_TRIANGLES);
    Path p=(Path)0;
    bounce=(Surface)0;
    if(h.index==INVALID) {
        p.environment=true;
        p.endpoint=l;
        p.invGeometry=1;
        p.radiance=skyRadiance(l);
    } else {
        p.endpoint=origin+l*h.distance;
        p.normal=h.normal;
        p.invGeometry=sq(h.distance)/max(0.0001,dot(p.normal,-l));
        p.radiance=shadeVertex(p.endpoint,h,l,bounce,p.lamps,rng);
    }
    return p;
}
Path tracePath(Surface s,float3 l,inout uint rng) {
    Surface bounce;
    Path p=traceVertex(s,l,rng,bounce);
    if(!p.environment) {
        Continuation ray;
        if(sampleContinuation(bounce,rng,1,ray))
            p.radiance+=shadeContinuation(ray,p.lamps,rng);
    }
    return p;
}
// A ray provides one direction proposal for both a finite vertex and
// the sky behind it. A different receiver may see past the occluder.
// Select one of these two terms, retaining the probability in its PDF.
// Preserve useful bounces when both contribute. The environment is
// known to be hidden from this particular receiver.
Path skyPath(float3 direction) {
    Path p=(Path)0;
    p.environment=true;
    p.endpoint=direction;
    p.invGeometry=1;
    p.radiance=skyRadiance(direction);
    return p;
}
bool proposeSky(float finiteTarget,float skyTarget,inout float pdf,inout uint rng) {
    if(!(skyTarget>0))return false;
    float q=finiteTarget>0?min(0.25,skyTarget/(skyTarget+finiteTarget)):1;
    bool selected=random01(rng)<q;
    pdf*=selected?q:1-q;
    return selected;
}
GI finishGI(Surface s,Path p,float3 l,float pdf,bool shareSky,inout uint rng) {
    GI r=(GI)0;
    r.stream.mass=1;
    if(pdf<=1e-9)return r;
    // The sky and the first finite hit share the same primary ray.
    float3 response=total(bsdf(s,l));
    float t=pathTarget(response,p);
    if(shareSky && !p.environment) {
        Path sky=skyPath(l);
        float e=pathTarget(response,sky);
        if(proposeSky(t,e,pdf,rng)) {
            p=sky;
            t=e;
        }
    }
    r.path=p;
    r.stream.selectedTarget=t;
    r.stream.sum=t/pdf;
    return r;
}
GI initialGI(Surface s,inout uint rng,bool shareSky=false) {
    float pdf;
    float3 l=sampleDirection(s,pdf,rng);
    Path p=(Path)0;
    if(pdf>1e-9)p=tracePath(s,l,rng);
    return finishGI(s,p,l,pdf,shareSky,rng);
}
#endif
