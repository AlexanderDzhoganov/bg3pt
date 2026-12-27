// Run divergent fresh reflection / disocclusion paths in full subgroups.
// Continue the RNG after the pilot lookup to preserve its proposal law.
#include "resolve_io.hlsli"
#include "bounce.hlsli"

#ifndef BG3PT_CONTINUE
// Most first hits require no diffuse continuation. Pack the surviving
// rays tightly to avoid running a nearly empty wave at the third vertex.
// The bounded queue is an optimization. Overflow paths finish in place.
bool deferRay(uint2 task,float3 radiance,Continuation ray,uint rng) {
    uint count=WaveActiveCountBits(true);
    uint prefix=WavePrefixCountBits(true);
    uint first=0;
    uint capacity=continuationCapacity();
    if(WaveIsFirstLane()){
        InterlockedAdd(work[3].y,count,first);
        if(first<capacity) {
            uint stride=128*workRows();
            uint groups=(min(first+count,capacity)+stride-1)/stride;
            if(first<=stride*(groups-1))InterlockedMax(work[2].x,groups);
        }
    }
    uint entry=WaveReadLaneFirst(first)+prefix;
    if(entry>=capacity)return false;
    uint pitch;
    uint base=continuationOffset(entry,pitch);
    work[base]=task;
    work[base+pitch]=asuint(ray.origin.xy);
    work[base+2*pitch]=asuint(float2(ray.origin.z,ray.direction.x));
    work[base+3*pitch]=asuint(ray.direction.yz);
    work[base+4*pitch]=asuint(ray.weight.xy);
    work[base+5*pitch]=uint2(asuint(ray.weight.z),rng);
    work[base+6*pitch]=asuint(radiance.xy);
    work[base+7*pitch]=uint2(asuint(radiance.z),0);
    return true;
}
#endif

[numthreads(128,1,1)]
void main(uint2 group:SV_GroupID,uint lane:SV_GroupIndex) {
    uint entry=(group.x*workRows()+group.y)*128+lane;
#ifdef BG3PT_CONTINUE
    if(entry>=min(continuationCapacity(),work[3].y))return;
    uint pitch;
    uint base=continuationOffset(entry,pitch);
    uint2 task=work[base];
#else
    if(entry>=work[1].y)return;
    uint2 task=work[4+entry];
#endif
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
    if(pdf>1.e-9){
#ifdef BG3PT_CONTINUE
        // Replay only the primary direction draw from its seed. Keep
        // both vertex estimates in float until the final formatted write.
        Continuation next;
        next.origin=asfloat(uint3(work[base+pitch],work[base+2*pitch].x));
        next.direction=asfloat(uint3(work[base+2*pitch].y,work[base+3*pitch]));
        next.weight=asfloat(uint3(work[base+4*pitch],work[base+5*pitch].x));
        uint state=work[base+5*pitch].y, lamps=0;
        float3 radiance=asfloat(uint3(work[base+6*pitch],work[base+7*pitch].x));
        radiance+=shadeContinuation(next,lamps,state);
#else
        // A dielectric's faint reflected light rarely needs as many
        // continuations as a mirror. Always trace the first hit and its
        // direct lighting. Thin only the next diffuse bounce, compensating
        // surviving paths in sampleContinuation.
        float importance=1;
        if(support && (params.flags&(1u<<30))) {
            float3 f=specularAlbedo(s);
            importance=clamp(1.5*sqrt(max(f.x,max(f.y,f.z))),0.3,1);
        }
        Surface bounce;
        Path ray=traceVertex(s,l,rng,bounce);
        float3 radiance=ray.radiance;
        if(!ray.environment) {
            if((params.flags&1) && (support||dot(l,reflect(-s.v,s.n))>0.85))
                guideDistance[pixel]=length(ray.endpoint-pathOrigin(s,l));
            Continuation next;
            if(sampleContinuation(bounce,rng,importance,next)){
                if(params.flags>>31) {
                    if(deferRay(task,radiance,next,rng))return;
                }
                radiance+=shadeContinuation(next,ray.lamps,rng);
            }
        }
#endif
        // Resolve already wrote the rounded values. Rejected directions
        // and paths returning no light leave both outputs unchanged.
        if(!any(radiance))return;
        fresh=weighted(bsdf(s,l),radiance/pdf);
    }else return;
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
}
