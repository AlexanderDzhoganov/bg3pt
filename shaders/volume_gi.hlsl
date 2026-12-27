// Sample incident paths in the medium itself. Unlike a surface diffuse
// proposal, a phase-function proposal has support on the full sphere.
#define BG3PT_ATLAS 16
#define BG3PT_VOLUME_PROPOSAL
#include "gi.hlsli"
#include "bounce.hlsli"
#include "medium.hlsli"
[[vk::binding(9)]] Texture2D<float> endSlice;
[[vk::binding(10),vk::image_format("rgba16f")]] RWTexture3D<float4> incident;
[[vk::binding(13)]] RWStructuredBuffer<PackedGI> candidates;

[numthreads(4,4,4)]
void main(uint3 id:SV_DispatchThreadID) {
    if(any(id>=probeExtent()))return;
    uint index=probeIndex(id);
    uint seed=hash32(index^hash32(params.frame+1193));
    uint2 size;
    endSlice.GetDimensions(size.x,size.y);
    uint2 first=id.xy*4;
    uint2 span=min(uint2(4,4),size-first);
    float2 xy=insideFootprint(first+random2(seed)*span,first+span);
    float base=4*id.z;
    // The full 4x4 footprint shares this proposal. A jittered point on
    // foreground geometry cannot reject all the rays behind its edge.
    // Use the deepest valid column when the first one ends too soon.
    float last=round(endSlice[uint2(xy)]*255);
    if(base>last){
        uint2 best=first;
        [unroll]for(uint j=0;j<16;++j){
            uint2 p=first+min(uint2(j&3,j>>2),span-1);
            float limit=round(endSlice[p]*255);
            if(limit>last){last=limit;best=p;}
        }
        if(base>last){
            candidates[index]=(PackedGI)0;
            return;
        }
        xy=insideFootprint(best+frac(xy),best+1);
    }
    float2 uv=froxelUV(xy,size);
    // The limit is the final visible slice, inclusive. Sampling even
    // one slice past it can start a ray on the far side of the blocker.
    uint3 extent;
    incident.GetDimensions(extent.x,extent.y,extent.z);
    float stop=min(min(base+4,last+1),float(extent.z));
    float z=min(base+random01(seed)*(stop-base),asfloat(asuint(stop)-1));
    float3 ray=froxelRay(uv);
    float3 axis=normalize(ray);
    float g=clamp(grid.row[20].z,-0.95,0.95);
    // Stratify the azimuth and elevation independently. Reuse the
    // sequence across a tile with different offsets so a single frame
    // contains all 16 strata as well. A new scramble every 16 frames
    // avoids a permanent correlation between azimuth and phase.
    uint tile=probeIndex(uint3(id.xy>>2,id.z));
    uint scramble=hash32(tile+hash32(params.frame>>4));
    uint phaseIndex=(params.frame+(id.x&3)+4*(id.y&3))&15;
    uint2 stratum=uint2((phaseIndex*5)&15,reversebits(phaseIndex)>>28);
    stratum^=uint2(scramble,scramble>>4)&15;
    float2 u=(stratum+random2(seed))*(1.0/16);
    // In a downward view most phase proposals miss a clear sky. Mix
    // in the upper hemisphere with the actual mixture density so a
    // surface hit can still supply an indirect path in any direction.
    float pSky=world.row[15].x>0 || any(world.row[10].rgb>0)?0.375:0;
    float3 l=random01(seed)<pSky?skyDirection(u):samplePhase(axis,g,u);
    float pdf=lerp(abs(g)<=0.001?0.25*INV_PI:phase(l,axis,g),l.y>=0?0.5*INV_PI:0,pSky);
    Surface s=(Surface)0;
    s.p=ray*distanceAt(z);
    GI proposal=(GI)0;
    proposal.path=tracePath(s,l,seed);
    if(!proposal.path.environment && (params.flags&512u)) {
        // Both endpoints share the same direction and phase at this
        // probe. Visibility is tested after reconnecting in volume.hlsl.
        Path sky=skyPath(l);
        if(proposeSky(luminance(proposal.path.radiance),luminance(sky.radiance),pdf,seed))
            proposal.path=sky;
    }
    proposal.stream.mass=1;
    proposal.stream.selectedTarget=1;
    proposal.stream.sum=1/pdf;
    candidates[index]=packGI(proposal,s,0);
}
