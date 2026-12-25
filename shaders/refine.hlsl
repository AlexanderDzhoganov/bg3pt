// Run divergent fresh reflection / disocclusion paths in full subgroups.
// Continue the RNG after the pilot lookup to preserve its proposal law.
#define BG3PT_REFINE
#include "resolve_io.hlsli"
#include "bounce.hlsli"

[numthreads(128,1,1)]
void main(uint2 group:SV_GroupID,uint lane:SV_GroupIndex) {
    uint entry=(group.x*workRows()+group.y)*128+lane;
    if(entry>=work[1].y)return;
    uint2 task=work[2+entry];
    uint index=task.x&0x7fffffffu;
    uint2 pixel=uint2(index%params.size.x,index/params.size.x);
    uint rng=task.y;
    bool support=(task.x>>31)!=0;
    Surface s=surfaceAt(pixel);
    float3 l;
    float pdf;
    if(support){
        l=ggxDirection(s,random2(rng));
        pdf=dot(l,s.n)>0 ? ggxDensity(s,l) : 0;
    }else{
        l=sampleDirection(s,pdf,rng);
    }
    Lobes fresh=(Lobes)0;
    float distance=65504;
    if(pdf>1.e-9){
        Path ray=tracePath(s,l,rng);
        fresh=weighted(bsdf(s,l),ray.radiance/pdf);
        if(!ray.environment && (support||dot(l,reflect(-s.v,s.n))>0.85))
            distance=length(ray.endpoint-pathOrigin(s,l));
    }
    // The full-resolution resolve has already added the eye-ray source.
    // Extra contributions see only its transmittance.
    float3 T;
    airLookup(pixel,s.depth,T);
    fresh=weighted(fresh,T);
    if(!support){
        if(s.kind==3)fresh.diffuse/=max(0.015,s.diffuse);
        diffuse[pixel]=sanitize(diffuse[pixel]+fresh.diffuse);
    }
    specular[pixel]=sanitize(specular[pixel]+fresh.specular*(support?glossyBlend(s):1));
    if(params.flags&1)guideDistance[pixel]=distance;
}
