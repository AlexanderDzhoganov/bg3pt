#define BG3PT_FIBER 20
#define BG3PT_ATLAS 18
#include "gi.hlsli"
[[vk::binding(16)]] StructuredBuffer<PackedGI> historyGI;
[[vk::binding(17)]] RWStructuredBuffer<PackedGI> outputGI;

[[vk::binding(19)]] Texture2D<float3> emission;
#include "bounce.hlsli"

// Test a fresh path at the receiver that supplied a previous reservoir.
// The previous camera axes include its projection and jitter.
// Geometry is tested against the one acceleration structure held live.
bool supported(uint id,PackedGI history,Path path){
    uint2 tile=uint2(id%params.tiles.x,id/params.tiles.x);
    uint2 source=pilotAt(tile,params.frame-1);
    float2 uv=((source+0.5)/float2(params.size)-viewport.row[0].zw)/viewport.row[0].xy;
    float2 xy=uv*float2(2,-2)+float2(-1,1)-float2(params.previousRight.w,params.previousUp.w);
    Surface other=(Surface)0;
    other.depth=receiverDepth(history);
    other.p=params.previousOrigin+other.depth*(params.previousForward+
             xy.x*params.previousRight.xyz+xy.y*params.previousUp.xyz);
    other.n=unpackOct(history.b.z>>16);
    other.kind=(history.b.w>>16)&7;
    Connection c=connect(other,path);
    if(dot(other.n,c.direction)<=0 && backProbability(other)==0)return false;
    // Both proposals can sample the sky regardless of local occlusion.
    // Visibility belongs to the final receiver, after selection.
    if(path.environment)return true;
    if(!path.environment && (c.distance<footprint(other)*5 || c.jacobian<0.18 || c.jacobian>5.5))return false;
    // The current acceleration structure is the only one held live.
    return visibleConnection(other,path,c);
}

void reuseGI(inout GI combined,inout float freshMass,GI fresh,Surface s,int2 p,
             uint cap,uint domain,inout uint rng) {
    if(!inside(p))return;
    uint id=tileIndex(tileOf(uint2(p)));
    PackedGI history=historyGI[id];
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
    if(params.candidates>=2){
        // Split the contribution of every path before choosing a sample.
        // Each old receiver accounts for M/(1+sum M) on its support.
        // Give that share back to the fresh estimate where that receiver
        // could not have sampled the path. Do not amplify the *other*
        // candidates in the reservoir when a fresh path wins.
        if(fresh.stream.sum>0 && !supported(id,history,fresh.path))freshMass+=mass;
        if(weight>0 && !old.environment && !visibleConnection(s,old,c))weight=0;
    }
    if(choose(combined.stream,t,weight,mass,rng)){
        old.invGeometry=c.invGeometry;
        ++old.age;
        combined.path=old;
    }
}

[numthreads(8,8,1)]
void main(uint2 tile:SV_DispatchThreadID) {
    if(any(tile>=params.tiles))return;
    uint id=tileIndex(tile);
    uint2 pixel=pilotPixel(tile);
    Surface s=surfaceAt(pixel);
    if(sky(s)||s.kind==1||params.mode==14){
        outputGI[id]=(PackedGI)0;
        return;
    }
    uint rng=hash32(id^hash32(params.frame+331u));
    GI r=initialGI(s,rng,params.candidates>=2);
    uint domain=sourceDomain(pixel,s);
    if(params.history!=0 && s.rough>0.15){
        int2 p=previousPixel(pixel);
        GI combined=(GI)0;
        // A zero-radiance draw still counts. Retain the fresh endpoint
        // when all weights vanish, or the next frame will condition reuse
        // on the previous sample being bright.
        combined.path=r.path;
        float freshMass=1;
        bool corrected=params.candidates>=2;
        uint count=corrected?max(1u,params.spatial):1+params.spatial;
        [loop] for(uint j=0;j<count;++j) {
            // At the default budget use one previous receiver from a
            // mixture centred on the reprojection. Larger budgets add
            // spatial receivers. Make this choice before reading history.
            float2 u=random2(rng);
            bool neighbor=j!=0;
            if(corrected && !neighbor && params.spatial && u.y<0.4) {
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
