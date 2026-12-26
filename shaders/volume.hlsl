#define BG3PT_ATLAS 16
#include "gi.hlsli"

// Trace incident lighting in a jittered froxel grid. The density and the
// integration of scattering/extinction along each ray belong to the medium.
[[vk::binding(9)]] Texture2D<float> endSlice;
[[vk::binding(10),vk::image_format("rgba16f")]] RWTexture3D<float4> incident;
[[vk::binding(13)]] StructuredBuffer<PackedGI> candidates;
[[vk::binding(17),vk::image_format("rgba16f")]] RWTexture3D<float4> bounced;
[[vk::binding(18)]] Texture3D<float4> coefficients;
#include "medium.hlsli"
#include "beam.hlsli"

// Reconnect paths sampled in the local volume, including paths that
// escape to the sky even when there is no visible surface on the camera
// ray. Evaluate the phase function at the destination and only trace
// visibility for the selected sample.
float3 indirectScattering(Surface s,uint3 cell,float3 forward,float g,float3 scatter,inout uint rng) {
    // Use the nearest probe on each axis, keeping support continuous
    // within the block instead of choosing one random neighbour.
    int3 center=int3(cell/2);
    int3 side=int3(cell&1)*2-1;
    GI r=(GI)0;
    [loop]for(uint j=0;j<4;++j){
        int3 neighbor=center+side*int3(j==1,j==2,j==3);
        if(any(neighbor<0)||any(neighbor>=int3(probeExtent())))continue;
        PackedGI b=candidates[probeIndex(uint3(neighbor))];
        if(!(b.b.w&31))continue;
        if(!b.b.x){r.stream.mass+=1;continue;}
        Path p=unpackGI(b);
        Connection c=connect(s,p);
        if(c.jacobian<0.15 || c.jacobian>6)continue;
        float w=f16tof32(b.b.y&65535);
        float t=phase(c.direction,forward,g)*luminance(p.radiance);
        if(choose(r.stream,t,t*w*c.jacobian,1,rng))r.path=p;
    }
    float weight=finalize(r.stream);
    if(!(weight>0))return 0;
    Connection c=connect(s,r.path);
    if(!visibleConnection(s,r.path,c))return 0;
    // The convolution of two Henyey-Greenstein phase functions has
    // anisotropy g*g. Use the same selected direction and visibility
    // for the extra sky event. Nearby finite hits retain their radiance.
    float3 angular=phase(c.direction,forward,g);
    if(r.path.environment)angular+=scatter*phase(c.direction,forward,g*g);
    return r.path.radiance*weight*angular;
}
// Direct sun visibility can change within one depth interval of the
// bounce grid. Project the two depth strata separately so that a thin
// sun shaft cannot blink out along both layers on a single shadow miss.
float3 sunlightAt(float3 ray,float slice) {
    Surface s=(Surface)0;
    s.p=ray*distanceAt(slice);
    Incident sun=incidentAt(s,SUN);
    if(any(sun.radiance>0) && unblocked(s,sun.l,sun.distance,true))return sun.radiance;
    return 0;
}
float4 directAt(float3 L,float3 ray,float z,float jitter,float g,inout float3 secondSun) {
    if((params.mode!=7 || params.strideY!=0) && world.row[15].w>0){
        // A thin shaft can traverse just part of a far depth slice.
        // Paired samples cover both halves without widening it in XY.
        bool split=(params.flags&(1u<<30))!=0;
        float u=jitter*(split?0.5:1);
        float3 sun=sunlightAt(ray,z+u);
        if(split)sun=(sun+sunlightAt(ray,z+u+0.5))*0.5;
        sun*=world.row[15].w;
        float3 forward=normalize(ray);
        if(params.mode!=7)L+=sun*phase(world.row[0].xyz,forward,g);
        if(params.strideY!=0)secondSun+=sun*phase(world.row[0].xyz,forward,g*g);
    }
    return float4(all(isfinite(L))?clamp(L*32.0,0,64000):0,1);
}
[numthreads(4,4,4)]
void main(uint3 id:SV_DispatchThreadID) {
    uint3 extent,directSize;
    bounced.GetDimensions(extent.x,extent.y,extent.z);
    if(any(id>=extent))return;
    incident.GetDimensions(directSize.x,directSize.y,directSize.z);
    uint3 lower=uint3(id.xy,id.z*2),upper=lower+uint3(0,0,1);
    bool second=upper.z<directSize.z;
    if(params.mode==14){
        bounced[id]=float4(0,0,0,1);
        incident[lower]=float4(0,0,0,1);
        if(second)incident[upper]=float4(0,0,0,1);
        return;
    }
    uint2 size;
    endSlice.GetDimensions(size.x,size.y);
    int2 first=id.xy*2;
    uint z=id.z*2;
    // Keep an extra sample across the boundary for trilinear filtering.
    int2 edge=int2(size)-1;
    float m0=max(endSlice[first],endSlice[min(first+int2(1,0),edge)]);
    float m1=max(endSlice[min(first+int2(0,1),edge)],endSlice[min(first+1,edge)]);
    if(z>uint(round(max(m0,m1)*255))+2){
        bounced[id]=0;
        incident[lower]=0;
        if(second)incident[upper]=0;
        return;
    }
    uint cellIndex=id.x+extent.x*(id.y+extent.y*id.z);
    uint seed=hash32(cellIndex+hash32(params.frame));
    // Cover a 2x2x2 stratification of the incident cell in eight
    // frames. Vary the subcell order spatially to break up moving edges.
    uint phaseIndex=(params.frame^(params.frame>>1)^hash32(cellIndex+173))&7;
    uint3 offset=uint3(phaseIndex,phaseIndex>>1,phaseIndex>>2)&1;
    float2 jitter=random2(seed);
    float3 u=(float3(offset)+float3(jitter,random01(seed)))*0.5;
    float2 xy=float2(first)+u.xy*min(float2(2,2),float2(size)-first);
    float last=round(endSlice[min(int2(xy),edge)]*255);
    if(z>last && z<=round(max(m0,m1)*255)){
        // Sample an open column rather than tracing from inside the
        // foreground object at a silhouette.
        int2 best=first;
        [unroll]for(int j=0;j<4;++j){
            int2 p=min(first+int2(j&1,j>>1),edge);
            float limit=round(endSlice[p]*255);
            if(limit>last){last=limit;best=p;}
        }
        xy=best+frac(xy);
    }
    float2 uv=froxelUV(xy,size);
    uint2 pixel=min(uint2(uv*params.size),params.size-1);
    float3 dir=froxelRay(uv);
    float3 fwd=normalize(dir);
    Surface s=(Surface)0;
    s.channel=32;
    float slice=z+u.z*clamp(last+1.0-z,1.0,2.0);
    s.p=dir*distanceAt(slice);
    s.depth=viewDepth(s.p);
    float radius2=clamp(exp2(2*(grid.row[25].x*slice+grid.row[25].z)),0.1,2.0);
    float g=clamp(grid.row[20].z,-0.95,0.95);
    float3 L=0;
    if(params.mode!=7){
        L+=areaLighting(s,true,fwd,g,seed).diffuse;
        L+=localScattering(s,cellAt(pixel,s.depth),fwd,g,radius2,seed);
    }
    float3 B=0;
    // Approximate one additional event in a locally homogeneous medium.
    // Integrate sigma_s * exp(-sigma_t * r) over a finite neighbourhood.
    // Use a shorter segment near the eye where the visible volume narrows.
    // No scattering material or no incident light gives exactly zero.
    float3 scatter=0;
    [branch]if(params.strideY!=0){
        float4 sigma=coefficients[uint3(id.xy/2,id.z)];
        // Use the path length along this ray. Axial view depth
        // shortens the available segment toward the edge of a wide lens.
        float range=min(0.35*max(0,dot(s.p,fwd)),float(params.strideY));
        if(sigma.w>1.e-6)
            scatter=saturate(sigma.rgb/sigma.w)*(1-exp(-sigma.w*range));
    }
    if(params.mode!=6)B=indirectScattering(s,id,fwd,g,scatter,seed);
    // Integration expects the light field in 32 times pre-exposed units.
    // A Bayer permutation gives each 2x2 neighbourhood all four depth
    // quartiles. Advance by a base-two radical inverse so every ray
    // visits all sixteen bins over sixteen visits to the same corner.
    // Neighbours share the scramble to retain their relative positions.
    uint scramble=hash32((id.x>>2)+extent.x*((id.y>>2)+extent.y*id.z));
    uint a=id.x^id.y;
    uint bin=((a&1)<<3)|((id.y&1)<<2)|(a&2)|((id.y>>1)&1);
    bool interleave=(params.flags>>31)!=0;
    // Sweep all four depth quartiles on consecutive frames. Each
    // corner also covers every stratum over the next sixteen cycles.
    uint phase=params.frame&3;
    uint sequence=interleave?((params.frame>>2)^phase):params.frame;
    uint zbin=bin^(reversebits(sequence)>>28)^(scramble&15);
    float jitterZ=(zbin+random01(seed))*(1.0/16);
    float2 center=first+min(float2(2,2),float2(size)-first)*0.5;
    float2 dx=(xy-center)*0.38;
    if(interleave) {
        center=first+1.0;
        dx=beamOffset(params.frame,z);
    }
    float3 ray=froxelRay(froxelUV(min(center+dx,float2(size)-0.5),size));
    float3 secondSun=0;
    incident[lower]=directAt(L,ray,z,jitterZ,g,secondSun);
    if(second){
        if(interleave) {
            dx=-beamOffset(params.frame,z+1);
            jitterZ=1-jitterZ;
        }
        ray=froxelRay(froxelUV(min(center-dx,float2(size)-0.5),size));
        incident[upper]=directAt(L,ray,z+1,jitterZ,g,secondSun);
    }
    // Feed the second event to the wider indirect reconstruction.
    // Direct light keeps the per-slice visibility and sharper footprint.
    B+=secondSun*scatter*(second?0.5:1);
    bounced[id]=float4(all(isfinite(B))?clamp(B*32.0,0,64000):0,1);
}
