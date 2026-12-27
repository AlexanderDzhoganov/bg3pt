#define BG3PT_SPECIALIZE_RESOLVE
#include "resolve_io.hlsli"
[[vk::binding(30)]] StructuredBuffer<PackedGI> previousGI;

Lobes sharedLighting(Surface s,uint2 pixel,out float distance,out bool support,inout uint rng) {
    distance=65504;
    support=false;
    Lobes result=(Lobes)0;
    uint2 tile=tileOf(pixel);
    PackedGI info=currentGI[tileIndex(tile)];
    bool own=all(pilotPixel(tile)==pixel);
    bool temporal=false;
    // A shifted sample can miss sky that was hidden at the source. For a
    // stationary pixel sampled directly last frame, prefer its own path.
    // Recheck the material, light identities and current visibility.
    if(!own && (params.flags&32)!=0 && params.history!=0 &&
       all(pixel==pilotAt(tile,params.frame-1)) && all(previousPixel(pixel)==int2(pixel))){
        PackedGI other=previousGI[tileIndex(tile)];
        if(compatibleGI(other,s,true) && historyAge(other)<4 &&
           (other.a.w>>16)==pathDomain(sourceDomain(pixel,s),unpackGI(other).lamps)){
            info=other;
            temporal=true;
        }
    }
    if(!own && !temporal && !compatibleGI(info,s)){
        // A random nearby pixel can map straight back to the tile we
        // just rejected. Test the other three tiles meeting at this
        // pixel's corner, closer axial neighbours before the diagonal.
        uint order=hash32(pixel.x+pixel.y*params.size.x+params.frame);
        uint2 stride=threePixelTiles?uint2(3,3):uint2(params.strideX,params.strideY);
        uint2 local=pixel-tile*stride;
        // Pick the nearest edge on each axis. A centre pixel in an odd
        // tile is equidistant from both neighbours, so alternate sides.
        uint2 side=(2*local+(uint2(order>>1,order>>2)&1))>=stride;
        int2 adjacent=2*int2(side)-1;
        uint axis=order&1;
        bool found=false;
        [loop] for(uint j=0;j<3;++j) {
            int2 offset=j==2?adjacent:((axis^j)?int2(adjacent.x,0):int2(0,adjacent.y));
            int2 candidate=int2(tile)+offset;
            if(any(candidate<0) || any(candidate>=int2(params.tiles)))continue;
            PackedGI other=currentGI[tileIndex(uint2(candidate))];
            if(compatibleGI(other,s)){
                info=other;
                tile=uint2(candidate);
                found=true;
                break;
            }
        }
        // At motion-compensated edges the rotating pilot may have sampled
        // this receiver last frame. Check that receiver before tracing a
        // whole new path. Never carry lighting across a cut or relight.
        if(!found){
            if((params.flags&32)==0 || params.history==0)return result;
            int2 prev=previousPixel(pixel);
            if(!inside(prev))return result;
            info=previousGI[tileIndex(tileOf(uint2(prev)))];
            if(!compatibleGI(info,s,true) || historyAge(info)>=4)return result;
            if((info.a.w>>16)!=pathDomain(sourceDomain(pixel,s),unpackGI(info).lamps))return result;
            temporal=true;
        }
    }
    support=true;
    float W=f16tof32(info.b.y&65535);
    if(W<=0)return result;
    Path p=unpackGI(info);
    if(temporal){
        if(p.environment)p.radiance=skyRadiance(p.endpoint);
        else p.endpoint+=params.previousOrigin;
    }
    Connection c=connect(s,p);
    if(!own && !p.environment && c.distance<footprint(s)*5){
        // The current tile's pilot cannot stand in for the previous view.
        if(temporal){
            support=false;
            return result;
        }
        float z=receiverDepth(info);
        float3 pilot=worldRay(pilotPixel(tile))*(z/cam.row[12].y);
        p.endpoint+=s.p-pilot;
        c=connect(s,p);
        c.jacobian=1;
    }
    if(own)c.jacobian=1;
    if(c.jacobian<0.18||c.jacobian>5.5){
        support=false;
        return result;
    }
    if(s.kind!=4 && s.kind!=5 && dot(s.n,c.direction)<=0)return result;
    // Only the finite connection of a corrected reservoir was already
    // tested at its pilot. The sky can be hidden even at a fresh pilot.
    bool corrected=(params.flags&512)!=0;
    if((!own || (corrected?p.environment:p.age>0)) && !visibleConnection(s,p,c))return result;
    float specCos=dot(reflect(-s.v,s.n),c.direction);
    if(!p.environment && specCos>0.85)distance=c.distance;
    return weighted(bsdf(s,c.direction),p.radiance*(W*c.jacobian));
}

Lobes indirectLighting(Surface s,uint2 pixel,out float distance,inout uint rng) {
    bool support;
    Lobes reused=sharedLighting(s,pixel,distance,support,rng);
    // A neighbouring pixel rarely samples the narrow reflection peak
    // of a smooth surface. Keep the reused diffuse estimate, but trace a
    // current, visible-normal proposal for the specular lobe. At edges
    // with no compatible reservoir, estimate both lobes from a fresh path.
    float blend=glossyBlend(s);
    if(support && blend<=0)return reused;
    if(support && blend<1 && (params.flags&256u)!=0) {
        if(random01(rng)>=blend)return reused;
    }
    // Reserve a contiguous span for all active lanes, then publish the
    // minimum number of workgroups covering that span. No CPU readback.
    uint count=WaveActiveCountBits(true);
    uint prefix=WavePrefixCountBits(true);
    uint first=0;
    if(WaveIsFirstLane()){
        InterlockedAdd(work[1].y,count,first);
        uint stride=128*workRows();
        uint groups=(first+count+stride-1)/stride;
        if(first<=stride*(groups-1))InterlockedMax(work[0].x,groups);
    }
    uint entry=WaveReadLaneFirst(first)+prefix;
    uint index=pixel.y*params.size.x+pixel.x;
    work[4+entry]=uint2(index|(support?0x80000000u:0),rng);
    // The full-resolution pass already owns the distance output. A
    // queued path supplies a new hit or keeps the miss value below.
    distance=65504;
    if(support)reused.specular*=1-blend;
    return reused;
}

// Process full 8-by-32 blocks of workgroups together. Nearby rays then
// visit nearby geometry and material data. Preserve lane coordinates and
// leave partial blocks alone, including any threads past the viewport.
uint2 resolvePixel(uint2 launch) {
    if(!standardResolve)return launch;
    uint2 group=launch>>3;
    uint2 full=(params.size>>3)&~uint2(7,31);
    if(any(group>=full))return launch;
    uint i=(group.y&31)*full.x+group.x;
    uint2 block=uint2((i>>8)<<3,group.y&~31u);
    uint2 local=uint2(i&7,(i>>3)&31);
    return ((block+local)<<3)|(launch&7);
}

[numthreads(8,8,1)]
void main(uint2 launch:SV_DispatchThreadID) {
    uint2 pixel=resolvePixel(launch);
    if(any(pixel>=params.size))return;
    uint idx=pixel.y*params.size.x+pixel.x;
    uint rng=hash32(idx+hash32(params.frame));
    Surface s=surfaceAt(pixel);
    float3 diff=0,spec=0;
    float hit=65504;
    bool background=sky(s);
    if(background||s.kind==1||lightingMode()==14){
        nextDI[idx]=uint4(0,0,0,0);
    }else{
        Lobes di=directLighting(s,pixel,rng);
        Lobes gi=(Lobes)0;
        if(lightingMode()!=6 && lightingMode()!=9 && lightingMode()!=10)gi=indirectLighting(s,pixel,hit,rng);
        if(lightingMode()==7)di=(Lobes)0;
        float3 T;
        float3 haze=airLookup(pixel,s.depth,T);
        diff=(di.diffuse+gi.diffuse)*T+haze;
        spec=(di.specular+gi.specular)*T;
        // The engine applies skin reflectance after its separable SSS pass.
        if(s.kind==3)diff/=max(0.015,s.diffuse);
        if(lightingMode()==6 && s.rough<0.26 && (params.flags&1)){
            hit=intersect(s.p+s.n*offsetFor(s.p),reflect(-s.v,s.n),350).distance;
        }
    }
    if(lightingMode()==9) {
        Cell c=cellAt(pixel,s.depth);
        spec=float3(c.points,c.spots,c.count-c.points-c.spots)*0.18;
        diff=0;
    }
    if(lightingMode()==10 && !background){
        RayDesc shadow;
        float eps=offsetFor(s.p);
        shadow.Origin=s.p+s.n*eps;
        shadow.Direction=world.row[0].xyz;
        shadow.TMin=eps*0.5;
        shadow.TMax=700;
        RayQuery<RAY_FLAG_NONE> q;
        q.TraceRayInline(scene,RAY_FLAG_NONE,255,shadow);
        CHECK_CUTOUT(q,shadow,params.size)
        spec=0.1;
        if(q.CommittedStatus()==COMMITTED_TRIANGLE_HIT){
            bool hidden=q.CommittedInstanceContributionToHitGroupIndex()!=0;
            spec=feedbackInstance(q.CommittedInstanceID())?float3(1,0,0):(hidden?float3(0,0,1):float3(0,1,0));
            spec*=0.36+0.61/(1+q.CommittedRayT()*0.1);
        }
        diff=0;
    }
    diffuse[pixel]=sanitize(diff);
    specular[pixel]=sanitize(spec);
    if(params.flags&1){
        float3 albedo=s.diffuse;
        [branch] if(s.kind==5)albedo=fiberDiffuseAlbedo(s);
        guideDiffuse[pixel]=float4(background?0.5:albedo,1);
        guideSpecular[pixel]=float4(background?0:specularAlbedo(s),1);
        guideNormal[pixel]=background?0:float4(s.n,s.rough);
        guideDistance[pixel]=hit;
    }
}
