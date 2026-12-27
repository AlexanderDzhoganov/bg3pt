#define BG3PT_FIBER 20
#define BG3PT_ATLAS 18
#include "gi.hlsli"
[[vk::binding(16)]] StructuredBuffer<PackedGI> historyGI;
[[vk::binding(17)]] RWStructuredBuffer<PackedGI> outputGI;

[[vk::binding(19)]] Texture2D<float3> emission;
#include "bounce.hlsli"

#if defined(BG3PT_GI_PREPARE) || defined(BG3PT_GI_FINISH)
[[vk::constant_id(0)]] const bool singleReceiver=false;
#else
static const bool singleReceiver=false;
#endif
bool correctedGI() { return singleReceiver || params.candidates>=2; }

// Test a fresh path at the receiver that supplied a previous reservoir.
// The previous camera axes include its projection and jitter.
// Geometry is tested against the one acceleration structure held live.
bool supported(uint2 tile,PackedGI history,Path path){
    // The sky already stores a unit direction. Its support depends
    // on the old material and normal alone, independent of distance.
    Surface other=(Surface)0;
    other.n=unpackOct(history.b.z>>16);
    other.kind=(history.b.w>>16)&7;
    if(path.environment)return dot(other.n,path.endpoint)>0 || backProbability(other)!=0;
    uint2 source=pilotAt(tile,params.frame-1);
    float2 uv=((source+0.5)/float2(params.size)-viewport.row[0].zw)/viewport.row[0].xy;
    float2 xy=uv*float2(2,-2)+float2(-1,1)-float2(params.previousRight.w,params.previousUp.w);
    other.depth=receiverDepth(history);
    other.p=params.previousOrigin+other.depth*(params.previousForward+
             xy.x*params.previousRight.xyz+xy.y*params.previousUp.xyz);
    Connection c=connect(other,path);
    if(dot(other.n,c.direction)<=0 && backProbability(other)==0)return false;
    if(c.distance<footprint(other)*5 || c.jacobian<0.18 || c.jacobian>5.5)return false;
    // The current acceleration structure is the only one held live.
    return visibleConnection(other,path,c);
}

void reuseGI(inout GI combined,inout float freshMass,GI fresh,Surface s,int2 p,
             uint cap,uint domain,inout uint rng) {
    if(!inside(p))return;
    uint2 tile=tileOf(uint2(p));
    PackedGI history=historyGI[tileIndex(tile)];
    if(!compatibleGI(history,s,true))return;
    Path old=unpackGI(history);
    if(old.age>=12)return;
    if(old.environment)old.radiance=skyRadiance(old.endpoint);
    else {
        if((history.a.w>>16)!=pathDomain(domain,old.lamps))return;
        old.endpoint+=params.previousOrigin;
    }
    Connection c=connect(s,old);
    if(!old.environment && c.distance<footprint(s)*5)return;
    if(c.jacobian<0.18 || c.jacobian>5.5)return;
    uint mass=min(cap,history.b.w&31);
    float t=pathTarget(s,old,c.direction);
    float weight=t*f16tof32(history.b.y&65535)*mass*c.jacobian;
    if(correctedGI()){
        // Split the contribution of every path before choosing a sample.
        // Each old receiver accounts for M/(1+sum M) on its support.
        // Give that share back to the fresh estimate where that receiver
        // could not have sampled the path. Do not amplify the *other*
        // candidates in the reservoir when a fresh path wins.
        if(fresh.stream.sum>0 && !supported(tile,history,fresh.path))freshMass+=mass;
        if(weight>0 && !old.environment && !visibleConnection(s,old,c))weight=0;
    }
    if(choose(combined.stream,t,weight,mass,rng)){
        old.invGeometry=c.invGeometry;
        ++old.age;
        combined.path=old;
    }
}

// The reflection queue is idle until resolve. Use its storage for just
// the pilot rays that survive diffuse roulette. Keep all values at full
// precision and resume each ray's own RNG before reservoir selection.
// Store one field from 16 consecutive jobs together. Each job has
// 13 uint2 fields, starting at byte 128 after the dispatch header and padding.
static const uint jobPitch=16;
uint pilotOffset(uint entry) {
    uint start=entry&~(jobPitch-1u);
    return 16+13*start+(entry-start);
}
#ifdef BG3PT_GI_PREPARE
[[vk::binding(21)]] RWStructuredBuffer<uint2> jobs;
void enqueue(uint id,uint rng,float3 l,float pdf,Path p,Continuation ray) {
    uint count=WaveActiveCountBits(true);
    uint prefix=WavePrefixCountBits(true);
    uint first=0;
    if(WaveIsFirstLane()){
        InterlockedAdd(jobs[5].y,count,first);
        uint groups=(first+count+127)/128;
        if(first<=128*(groups-1))InterlockedMax(jobs[4].x,groups);
    }
    uint k=pilotOffset(WaveReadLaneFirst(first)+prefix);
    jobs[k]=uint2(id,rng);
    jobs[k+jobPitch]=asuint(l.xy);
    jobs[k+2*jobPitch]=asuint(float2(l.z,pdf));
    jobs[k+3*jobPitch]=asuint(p.endpoint.xy);
    jobs[k+4*jobPitch]=asuint(float2(p.endpoint.z,p.invGeometry));
    jobs[k+5*jobPitch]=asuint(p.normal.xy);
    jobs[k+6*jobPitch]=uint2(asuint(p.normal.z),p.lamps);
    jobs[k+7*jobPitch]=asuint(p.radiance.xy);
    jobs[k+8*jobPitch]=asuint(float2(p.radiance.z,ray.origin.x));
    jobs[k+9*jobPitch]=asuint(ray.origin.yz);
    jobs[k+10*jobPitch]=asuint(ray.direction.xy);
    jobs[k+11*jobPitch]=asuint(float2(ray.direction.z,ray.weight.x));
    jobs[k+12*jobPitch]=asuint(ray.weight.yz);
}
#endif
#ifdef BG3PT_GI_FINISH
[[vk::binding(21)]] StructuredBuffer<uint2> jobs;
[numthreads(128,1,1)]
void main(uint entry:SV_DispatchThreadID) {
    if(entry>=jobs[5].y)return;
    uint k=pilotOffset(entry);
    uint id=jobs[k].x;
    uint2 tile=uint2(id%params.tiles.x,id/params.tiles.x);
#else
[numthreads(8,8,1)]
void main(uint2 tile:SV_DispatchThreadID) {
    if(any(tile>=params.tiles))return;
    uint id=tileIndex(tile);
#endif
    uint2 pixel=pilotPixel(tile);
    Surface s=surfaceAt(pixel);
#ifdef BG3PT_GI_FINISH
    uint rng=jobs[k].y;
    float3 l=asfloat(uint3(jobs[k+jobPitch],jobs[k+2*jobPitch].x));
    float pdf=asfloat(jobs[k+2*jobPitch].y);
    Path path=(Path)0;
    path.endpoint=asfloat(uint3(jobs[k+3*jobPitch],jobs[k+4*jobPitch].x));
    path.invGeometry=asfloat(jobs[k+4*jobPitch].y);
    path.normal=asfloat(uint3(jobs[k+5*jobPitch],jobs[k+6*jobPitch].x));
    path.lamps=jobs[k+6*jobPitch].y;
    path.radiance=asfloat(uint3(jobs[k+7*jobPitch],jobs[k+8*jobPitch].x));
    Continuation ray;
    ray.origin=asfloat(uint3(jobs[k+8*jobPitch].y,jobs[k+9*jobPitch]));
    ray.direction=asfloat(uint3(jobs[k+10*jobPitch],jobs[k+11*jobPitch].x));
    ray.weight=asfloat(uint3(jobs[k+11*jobPitch].y,jobs[k+12*jobPitch]));
    path.radiance+=shadeContinuation(ray,path.lamps,rng);
    GI r=finishGI(s,path,l,pdf,correctedGI(),rng);
#else
    if(sky(s)||s.kind==1||params.mode==14){
        outputGI[id]=(PackedGI)0;
        return;
    }
    uint rng=hash32(id^hash32(params.frame+331u));
#ifdef BG3PT_GI_PREPARE
    float pdf;
    float3 l=sampleDirection(s,pdf,rng);
    Path path=(Path)0;
    if(pdf>1e-9) {
        Surface bounce;
        path=traceVertex(s,l,rng,bounce);
        if(!path.environment) {
            Continuation ray;
            if(sampleContinuation(bounce,rng,1,ray)){
                enqueue(id,rng,l,pdf,path,ray);
                return;
            }
        }
    }
    GI r=finishGI(s,path,l,pdf,correctedGI(),rng);
#else
    GI r=initialGI(s,rng,correctedGI());
#endif
#endif
    uint domain=sourceDomain(pixel,s);
    if(params.history!=0 && s.rough>0.15){
        int2 p=previousPixel(pixel);
        GI combined=(GI)0;
        // A zero-radiance draw still counts. Retain the fresh endpoint
        // when all weights vanish, or the next frame will condition reuse
        // on the previous sample being bright.
        combined.path=r.path;
        float freshMass=1;
        bool corrected=correctedGI();
        uint spatial=singleReceiver?1u:params.spatial;
        uint count=corrected?max(1u,spatial):1+spatial;
        [loop] for(uint j=0;j<count;++j) {
            // At the default budget use one previous receiver from a
            // mixture centred on the reprojection. Larger budgets add
            // spatial receivers. Make this choice before reading history.
            float2 u=random2(rng);
            bool neighbor=j!=0;
            if(corrected && !neighbor && spatial && u.y<0.4) {
                neighbor=true;
                u.y*=2.5;
            }
            int2 offset=neighbor?int2(round(uniformDisk(u)*9)):0;
            uint cap=corrected?(neighbor?1:2):(neighbor?3:8);
            reuseGI(combined,freshMass,r,s,p+offset,cap,domain,rng);
        }
        if(choose(combined.stream,r.stream.selectedTarget,r.stream.sum*freshMass,1,rng))
            combined.path=r.path;
        r=combined;
    }
    outputGI[id]=packGI(r,s,domain);
}
