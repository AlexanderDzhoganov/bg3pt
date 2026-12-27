#ifndef BG3PT_LIGHTS
#define BG3PT_LIGHTS
#include "scene.hlsli"
// Light IDs are local to a frame. Reuse always evaluates the new light at
// the destination. The high bits separate each authored light type.
static const uint SUN=0;
static const uint POINT_LIGHT=0x10000;
static const uint SPOT_LIGHT=0x20000;
static const uint PROJECTOR=0x30000;
// Direct history keeps the 16-bit emitter index and two type bits.
// Bits 18..23 hold a list position hint. Bits 24..31 hold the mass.
static const uint DI_KEY_MASK=0x3ffff;
struct Cell {uint first,points,spots,count,tag;};
Cell cellAt(uint2 pixel,float d) {
    Cell v=(Cell)0;
    float4 z=grid.row[30];
    uint width=asuint(grid.row[31].x);
    if(width==0)return v;
    uint slice=uint(clamp(log2(max(d,0.001))*z.x+z.y,0,float(asuint(grid.row[31].y))));
    uint2 xy=pixel/width;
    uint cell=(slice*uint(z.w)+xy.y)*uint(z.z)+xy.x;
    if(cell>=params.cells)return v;
    uint4 b=clusters[cell];
    v.first=b.x;
    v.tag=b.w;
    v.points=b.y&4095;
    v.spots=(b.y>>12)&4095;
    v.count=v.points+v.spots+(b.z&1023);
    if(v.first>params.listSize || v.count>params.listSize-v.first)v.count=0;
    return v;
}
Cell globalCell(Cell fallback){
    if(params.cells==0 || params.listSize<3 || !ownGrid(clusters[0].w))return fallback;
    Cell c=(Cell)0;
    c.first=3;
    c.points=indices[0];
    c.spots=indices[1];
    c.count=c.points+c.spots+(indices[2]&65535);
    if(c.count>params.listSize-3)return fallback;
    return c;
}
Cell offscreenCell(Cell fallback,float3 position){
    if(params.cells==0 || params.listSize<3 || !ownGrid(clusters[0].w))return fallback;
    uint start=indices[2]>>16;
    float3 p=position-(round(world.row[6].xyz)-world.row[6].xyz);
    if(start>0 && all(abs(p)<64)){
        uint3 i=uint3(clamp(floor(sign(p)*sqrt(abs(p)))+8,0,15));
        uint base=start+(i.x+16*(i.y+16*i.z))*BOUNCE_WORDS;
        if(base<params.listSize && params.listSize-base>=BOUNCE_WORDS){
            uint h=indices[base];
            Cell c=(Cell)0;
            c.first=base+1;
            c.points=h&255;
            c.spots=(h>>8)&255;
            c.count=h>>16;
            if(c.count<BOUNCE_WORDS && c.points+c.spots<=c.count)return c;
        }
    }
    return globalCell(fallback);
}
uint lightSlot(uint count,uint budget,uint i,float phase,float stride) {
    // When visiting every light, a nearly unit phase can round i+phase
    // to i+1. Use the exact integer slot on both surfaces and in fog.
    return budget==count?i:min(count-1,uint((i+phase)*stride));
}
uint keyAt(Cell c,uint j) {
    uint type=j<c.points?POINT_LIGHT:(j<c.points+c.spots?SPOT_LIGHT:PROJECTOR);
    uint index=indices[c.first+j];
    return index<65536?type|index:INVALID;
}
bool present(Cell c,uint key,inout uint slot) {
    // When the list is unchanged, verify the old slot with a single
    // fetch. The hint is never evidence of membership by itself.
    if(slot<c.count && keyAt(c,slot)==key)return true;
    uint first=key>=PROJECTOR?c.points+c.spots:(key>=SPOT_LIGHT?c.points:0);
    uint last=key>=PROJECTOR?c.count:(key>=SPOT_LIGHT?c.points+c.spots:c.points);
    [loop] for(uint j=first;j<min(last,c.count);++j)
        if(indices[c.first+j]==(key&65535)){slot=j;return true;}
    return false;
}

#include "daylight.hlsli"
float3 skyRadiance(float3 direction) {
    if((params.flags&8)==0 || direction.y<=0)return clearSky(direction);
    // Equal solid angle, with longitude wrapped across its seam. The atlas
    // contains pre-exposed scattered light plus transmitted sky, no sun disk.
    return unpackRGBE(materialAtlas[SKY_START+skyIndex(direction)]);
}
float cloudTransmission(uint2 p,uint start) {
    return asfloat(materialAtlas[SKY_START+start+p.y*SHADOW_WIDTH+p.x]);
}
float sampleShadow(float2 offset,uint start,float span){
    float2 residual=world.row[6].xz-shadowAnchor(world.row[6].xz,span);
    float2 xy=clamp(((residual+offset)/span+0.5)*SHADOW_WIDTH-0.5,0,SHADOW_WIDTH-1);
    uint2 lo=uint2(xy),hi=min(lo+1,SHADOW_WIDTH-1);
    float2 f=frac(xy);
    float top=lerp(cloudTransmission(lo,start),cloudTransmission(uint2(hi.x,lo.y),start),f.x);
    float bottom=lerp(cloudTransmission(uint2(lo.x,hi.y),start),cloudTransmission(hi,start),f.x);
    return lerp(top,bottom,f.y);
}
float cloudShadow(float3 position,uint start=CLOUD_SHADOW){
    float3 d=world.row[0].xyz;
    float2 offset=position.xz-position.y*d.xz/max(0.03,d.y);
    // Fade before the last fine texel. Both grids are snapped to the
    // world so motion alone cannot slide a mask over the ground.
    float r=max(abs(offset.x),abs(offset.y));
    bool nearGrid=start==CLOUD_SHADOW && (params.flags&64) && r<124;
    float first=sampleShadow(offset,nearGrid?NEAR_CLOUD_SHADOW:start,nearGrid?NEAR_SHADOW_SPAN:SHADOW_SPAN);
    [branch]if(nearGrid && r>108)
        return lerp(first,sampleShadow(offset,start,SHADOW_SPAN),(r-108)/16);
    return first;
}
float3 clearSolarPower(){
    if((params.flags&8)==0)return defaultSun();
    return asfloat(uint3(materialAtlas[SKY_START+CLEAR_START+SOLAR_INDEX],
                         materialAtlas[SKY_START+CLEAR_START+SOLAR_INDEX+1],
                         materialAtlas[SKY_START+CLEAR_START+SOLAR_INDEX+2]));
}
float3 solarPower(float3 position){
    return clearSolarPower()*((params.flags&8)!=0?cloudShadow(position):1);
}
float3 maskColour(uint index) {
    uint t=materialAtlas[index];
    float3 c=float3(t & 1023,(t>>10)&1023,(t>>20)&1023)/1023.0;
    return c*c;
}
float3 projectorColour(uint flags,float2 uv,bool volume) {
    uint slot=(flags>>1)-1;
    if(slot>=params.cookieCount)return 1;
    uint start=materialAtlas[COOKIE_TABLE+slot];
    if(start==0)return 1;
    --start;
    if(volume)start+=256*256;
    uint size=volume?64:256;
    float2 xy=clamp(uv*size-0.5,0,size-1);
    uint2 lo=uint2(xy),hi=min(lo+1,size-1);
    float2 w=frac(xy);
    float3 top=lerp(maskColour(start+lo.y*size+lo.x),maskColour(start+lo.y*size+hi.x),w.x);
    float3 bottom=lerp(maskColour(start+hi.y*size+lo.x),maskColour(start+hi.y*size+hi.x),w.x);
    return lerp(top,bottom,w.y);
}
struct Incident {
    float3 l,radiance;
    float distance,shadowWeight,fixture;
};
// Some authored emitters are area fills with a constant attenuation
// term. They can be placed inside the fixture, or behind the set. Respect
// their separate surface and participating-medium shadow controls. A
// shadowing source only ever uses visibility from the ray-traced scene.
float shadowStrength(uint flags,float weight,bool volume) {
    if(lightingMode()==12)return 1;
    return (flags&(volume?2u:1u))?saturate(weight):0;
}
// A positive bias mixes an inverse-square lamp with a constant fill.
// Estimate the fill fraction once per source using the same half-radius
// intensity as the game's pure fill lights. Varying this fraction with
// receiver distance would cut a dark ring into the centre of a brazier.
// Pure inverse-square lights remain fully occluded behind walls.
float lampShadowWeight(Light l,float invR2,bool volume) {
    float linked=shadowStrength(l.shadowFlags,l.shadowWeight,volume);
    if(l.bias<0 || lightingMode()==13)return linked;
    if(l.bias==0)return 1;
    return lerp(1,linked,l.bias/(4*invR2+l.bias));
}
#ifdef BG3PT_FIBER
// Cards approximate a continuous bundle of strands. Treat nearby layers
// in the same visible lock as a single attenuating medium. The deepest
// covered layer sets the path length independently of triangle order.
float strandVisibility(Surface s,float3 l,float lengthToLight,float fixture) {
    const float extent=.08;
    float offset=offsetFor(s.p);
    RayDesc ray;
    ray.Origin=pathOrigin(s,l);
    ray.Direction=l;
    ray.TMin=offset*.5;
    ray.TMax=max(offset,lengthToLight-2*offset);
    RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> q;
    q.TraceRayInline(scene,RAY_FLAG_NONE,lightingMode()==11?3:7,ray);
    float span=0;
    while(q.Proceed()){
        if(q.CandidateType()!=CANDIDATE_NON_OPAQUE_TRIANGLE)continue;
        float t=q.CandidateTriangleRayT();
        if(t>max(ray.TMax*.5,ray.TMax-fixture))continue;
        float3 p=ray.Origin+l*t;
        uint tri=triangleBase(q.CandidateInstanceID())+q.CandidatePrimitiveIndex()
                 +q.CandidateGeometryIndex()*params.alphaBase;
        if(!covered(p,params.size,tri,q.CandidateTriangleBarycentrics()))continue;
        uint2 px;
        if(t<extent && project(p,px) &&
           abs(viewDepth(p)-depth[px]*cam.row[12].y)<extent &&
           (uint(round(material[px].w*255))&7)==5){
            span=max(span,t);
            continue;
        }
        q.CommitNonOpaqueTriangleHit();
    }
    if(q.CommittedStatus()!=COMMITTED_NOTHING)return 0;
    if(span==0)return 1;
    float tint=sqrt(saturate(luminance(s.diffuse)));
    return tint*(1-smoothstep(.01,extent,span));
}
#endif
float localVisibility(Surface s,float3 l,float distance,float fixture=0) {
#ifdef BG3PT_FIBER
    [branch] if(s.kind==5 && lightingMode()!=12)return strandVisibility(s,l,distance,fixture);
#endif
    return unblocked(s,l,distance,false,fixture)?1:0;
}
float visibility(Surface s, Incident e) {
    if(e.shadowWeight<=0)return 1;
    return lerp(1,localVisibility(s,e.l,e.distance,e.fixture),e.shadowWeight);
}
Incident evaluateLight(Surface s,uint key,float minDistance2,bool volume=false) {
    Incident e=(Incident)0;
    uint index=key&65535;
    if(key==SUN) {
        e.l=world.row[0].xyz;
        e.radiance=solarPower(s.p);
        e.distance=700;
        e.shadowWeight=1;
    } else if(key>=PROJECTOR){
        if(index>=params.projectorCount)return e;
        Projector p=projectors[index];
        if(s.channel<32&&!(p.channels&(1u<<s.channel)))return e;
        float4 P=float4(s.p,1);
        float3 q=float3(dot(p.rowX,P),dot(p.rowY,P),dot(p.rowZ,P));
        if(any(q<=0)||any(q>=1))return e;
        float2 edge=saturate(min(q.xy,1-q.xy)*p.edge);
        float range=q.z<p.depthFade.x?saturate(q.z*p.depthFade.z):
                    q.z>p.depthFade.y?saturate((1-q.z)*p.depthFade.w):1;
        float3 v=float3(edge,range);
        uint curve=p.channels>>24;
        if(curve==1)v*=v;
        else if(curve==2)v=smoothstep(0,1,v);
        else if(curve==3)v=v*v*v*(10+v*(6*v-15));
        e.shadowWeight=shadowStrength(p.shadowFlags,p.shadowWeight,volume);
        e.l=safeNormal(p.direction);
        float dz=dot(e.l,p.rowZ.xyz);
        e.distance=max(0.01,abs(dz)>1e-6 ? (dz<0?-q.z:1-q.z)/dz : p.extent.z);
        e.radiance=projectorColour(p.flags,q.xy,volume)*max(0,p.radiance)*(v.x*v.y*v.z*((p.flags&1)?exposure[0]:1.0));
    } else {
        if(index>=params.lightCount)return e;
        Light l=lights[index];
        if(s.channel<32&&!(l.mask&(1u<<s.channel)))return e;
        float3 delta=l.position.xyz-s.p;
        float d2=max(dot(delta,delta),0.0001);
        float invR2=sq(l.position.w);
        float t=max(d2,minDistance2)*invR2;
        if(t>=1.0)return e;
        e.shadowWeight=lampShadowWeight(l,invR2,volume);
        // Only non-shadowing point lights can live in a translucent
        // fixture. Bound the allowance by both range and physical size.
        if(key<SPOT_LIGHT && !(l.shadowFlags&3) && l.bias>=0)
            e.fixture=min(.5,.06/max(.001,l.position.w));
        e.distance=sqrt(d2);
        e.l=delta/e.distance;
        float cone=0.25;
        if(key>=SPOT_LIGHT) {
            float angle=dot(-e.l,safeNormal(l.axis.xyz));
            cone=sq(saturate((angle-l.radiance.w)/max(1e-5,l.axis.w-l.radiance.w)));
        }
        float window=pow(max(1.e-6,1-t*t),max(0,l.falloff));
        float distanceFactor=(l.bias<0?4*invR2:rcp(max(minDistance2,d2)))+abs(l.bias);
        e.radiance=max(0,l.radiance.xyz)*(cone*INV_PI*window*distanceFactor*(l.exposure<0?exposure[0]:1));
    }
    return e;
}
Incident incidentAt(Surface s,uint key) {
    return evaluateLight(s,key,0);
}
float target(Surface s,Incident e) {
    return max(0,luminance(total(bsdf(s,e.l))*e.radiance));
}
struct DI {
    Stream stream;
    uint key,slot;
};
void proposeDI(inout DI r,Surface s,uint key,uint slot,float inversePdf,float mass,inout uint rng){
    Incident e=incidentAt(s,key);
    // A back-facing draw on a one-sided surface has zero weight.
    // The caller still counts the proposal mass.
    if(dot(s.n,e.l)<=0 && s.kind!=4 && s.kind!=5)return;
    float t=target(s,e);
    if(choose(r.stream,t,t*inversePdf*mass,0,rng)){
        r.key=key;
        r.slot=slot;
    }
}
DI initialDI(Surface s,Cell cell,uint budget,inout uint rng) {
    DI r=(DI)0;
    // Keep the solar disk in its own stratum. A bright sun behind
    // an opaque roof cannot displace the local emitters in this reservoir.
    r.stream.mass=1;
    // A one-element stratum has proposal probability one. Its target
    // cancels out, so shade the emitter once instead of evaluating both
    // the incident light and the BRDF again after selection.
    if(cell.count<=1) {
        if(cell.count==1 && budget>0){
            uint only=keyAt(cell,0);
            if(only!=INVALID){
                r.key=only;
                r.stream.sum=r.stream.selectedTarget=1;
            }
        }
        return r;
    }
    uint k=min(cell.count,budget);
    float stride=float(cell.count)/max(1u,k);
    float phase=random01(rng);
    [loop] for(uint i=0;i<k;++i){
        uint j=lightSlot(cell.count,k,i,phase,stride);
        proposeDI(r,s,keyAt(cell,j),j,stride,1,rng);
    }
    return r;
}
// Zero means the previous cell was fully enumerated or no eligible
// receiver was present. A nonzero tag and W=0 is a valid dark estimate.
uint directTag(Cell c,Surface s) {
    uint tag=c.tag;
    if(!ownGrid(tag)){
        // A raw list has no precomputed identity. Reconstruct the same
        // fingerprint for small explicit lists without a grid builder.
        if(c.count>32)return 0;
        tag=0;
        [loop] for(uint j=0;j<c.count;++j){
            uint index=indices[c.first+j];
            if(j<c.points+c.spots){
                if(index>=params.lightCount)return 0;
                tag=addEmitter(tag,emitterIdentity(index,lights[index],world.row[6].xyz));
            }else{
                if(index>=params.projectorCount)return 0;
                tag=addEmitter(tag,emitterIdentity(index,projectors[index]));
            }
        }
        tag=hash32(addEmitter(tag,listIdentity(c.points,c.spots,c.count-c.points-c.spots)));
    }
    return max(1u,((tag&65535u)^((s.channel+1)*1129u))&8191u);
}
void combineDI(inout DI r,Surface s,Cell c,uint tag,uint4 old,uint cap,bool temporal,inout uint rng){
    if(!tag || tag!=(old.w>>19) || !consistent(s,asfloat(old.z),old.w,(old.w>>16)&7,temporal))return;
    uint key=old.x&DI_KEY_MASK, slot=(old.x>>18)&63;
    float W=asfloat(old.y);
    uint M=min(old.x>>24,cap);
    if(!M)return;
    // The test for reuse must be independent of which random light won.
    // Count unsuccessful proposals too, or merging will brighten cells
    // where only a few lights have support on the receiving surface.
    if(W>0){
        if(key==SUN || !present(c,key,slot))return;
        proposeDI(r,s,key,slot,W,M,rng);
    }
    r.stream.mass+=M;
}
Lobes sunLighting(Surface s,inout uint rng) {
    Lobes dark=(Lobes)0;
    float3 l=world.row[0].xyz;
    if(dot(s.n,l)<=0 && s.kind!=4 && s.kind!=5)return dark;
    float3 power=solarPower(s.p);
    if(!any(power>0))return dark;
    float3 dir=normalize(tangentSample(l,float3(uniformDisk(random2(rng))*0.00465,1)));
    if(!unblocked(s,dir,700,true))return dark;
    return weighted(bsdf(s,l),power);
}
#include "area.hlsli"
Lobes shadeDI(Surface s,DI r,inout uint rng,bool secondary=false) {
    Lobes value=sunLighting(s,rng);
    Lobes area=areaLighting(s,false,0,0,rng,secondary);
    value.diffuse+=area.diffuse;
    value.specular+=area.specular;
    float W=finalize(r.stream);
    if(W<=0)return value;
    Incident e=incidentAt(s,r.key);
    if(!any(e.radiance>0) || (dot(s.n,e.l)<=0 && s.kind!=4 && s.kind!=5))return value;
    W*=visibility(s,e);
    if(W<=0)return value;
    Lobes local=weighted(bsdf(s,e.l),e.radiance*W);
    value.diffuse+=local.diffuse;
    value.specular+=local.specular;
    return value;
}
#endif
