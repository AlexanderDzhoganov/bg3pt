#ifndef BG3PT_GI
#define BG3PT_GI
#include "lights.hlsli"

struct Path {
    float3 endpoint; // direction for a path that escaped
    float3 normal;
    float3 radiance; // outgoing at secondary vertex, excludes primary BRDF
    float invGeometry;
    uint age,lamps;
    bool environment;
};
struct PackedGI {uint4 a,b;};
struct GI {
    Stream stream;
    Path path;
};
struct Connection {
    float3 direction;
    float distance,jacobian,invGeometry;
};

// A finite path can include a sampled light at each of its two
// scattering vertices. Store the light type and slot for both. The
// supported index range affects temporal reuse only, never current light.
uint lampSlot(uint key){
    if(key==SUN)return 0;
    uint id=key&65535;
    return id>=256?1:((key>>8)&768)|id;
}
uint vectorCode(float3 value,float scale) {
    uint3 q=asuint(int3(round(value*scale)));
    return q.x*137u+q.y*61u+q.z*257u;
}
uint powerCode(float3 value){
    // Coarse RGB bins retain history through small intensity fluctuations.
    uint3 q=asuint(max(value,0))>>21;
    return q.x+q.y*4099u+q.z*16785409u;
}
uint lampState(uint slot){
    if(slot==0)return 0;
    uint id=slot&255;
    uint type=slot>>8;
    if(type==3){
        if(id>=params.projectorCount)return INVALID;
        Projector p=projectors[id];
        float4 o=float4(-world.row[6].xyz,1);
        float3 centre=float3(dot(p.rowX,o),dot(p.rowY,o),dot(p.rowZ,o));
        return hash32(vectorCode(p.direction,64)+vectorCode(centre,16)*31u+
                      powerCode(p.radiance)*109u+p.flags*13u+p.channels);
    }
    if(!type || id>=params.lightCount)return INVALID;
    Light l=lights[id];
    uint code=vectorCode(l.position.xyz+world.row[6].xyz,4);
    if(type==2)code+=vectorCode(l.axis.xyz,32)*31u+asuint(l.axis.w);
    return hash32(code+powerCode(l.radiance.xyz)*109u+asuint(l.position.w)+l.mask);
}
uint pathDomain(uint domain,uint lamps){
    if(!lamps)return domain;
    uint a=lampState(lamps&1023);
    uint b=lampState(lamps>>10);
    if(a==INVALID || b==INVALID)return INVALID;
    return hash32(domain+31u*a+233u*b)&65535;
}

// Coordinates are camera relative. Keep 16/16/17 mantissa bits for
// finite positions and full precision for environment directions. The
// worst rounding error is under 0.000008 * distance, less than 5% of
// the ray offset. The two 10-bit light IDs fit without another buffer.
uint3 storeEndpoint(Path p) {
    uint3 b=asuint(p.endpoint);
    if(p.environment)return b;
    uint3 low=uint3(127,127,63);
    uint3 ids=uint3(p.lamps,p.lamps>>7,p.lamps>>14);
    return ((b+uint3(64,64,32))&~low)|(ids&low);
}

uint sourceDomain(uint2 pixel, Surface s){
    // A changed emitter set, sky intensity or sun invalidates radiance at
    // finite vertices. Use the global counts to avoid cell-edge flicker.
    // A valid global list always starts at index 3, even if it is
    // empty. Only the fallback needs the depth-dependent cluster.
    Cell c=globalCell((Cell)0);
    [branch] if(!c.first)c=cellAt(pixel,s.depth);
    uint sources=c.points+c.spots*131u+c.count*4099u;
    float3 sun=world.row[15].x>0 && world.row[23].w==0?
               world.row[23].rgb*world.row[15].y:world.row[1].rgb;
    float3 sky=lerp(world.row[10].rgb,world.row[11].rgb,skyBlend());
    uint3 power=uint3(powerCode(sun),powerCode(sky),asuint(max(0,world.row[15].x))>>18);
    sources+=(params.flags&2)*127u;
    uint3 axis=asuint(int3(round(world.row[0].xyz*64)));
    uint light=power.x+power.y*13u+power.z*199u+axis.x*17u+axis.y*1031u+axis.z*7u;
    return hash32(sources*19937u+light)&65535;
}

uint tileIndex(uint2 tile) {
    return tile.y*params.tiles.x+tile.x;
}
uint2 pilotAt(uint2 tile,uint frame) {
    uint selection=hash32(tileIndex(tile))+frame;
    uint2 stride=threePixelTiles?uint2(3,3):uint2(params.strideX,params.strideY);
    uint2 first=tile*stride;
    // Visit each valid pixel once per rotation, even in a partial tile.
    [branch] if(threePixelTiles && all(first+3u<=params.size))
        return first+uint2(selection%3,(selection/3)%3);
    uint2 span=min(stride,params.size-first);
    return first+uint2(selection%span.x,(selection/span.x)%span.y);
}
uint2 pilotPixel(uint2 tile){return pilotAt(tile,params.frame);}
uint2 tileOf(uint2 pixel) {
    if(threePixelTiles)return pixel/3u;
    return pixel/uint2(params.strideX,params.strideY);
}
PackedGI packGI(GI r,Surface s,uint domain) {
    PackedGI value;
    Path p=r.path;
    float W=finalize(r.stream);
    value.a=uint4(storeEndpoint(p),packOct(p.normal)|(pathDomain(domain,p.lamps)<<16));
    // The target and proposal weights are homogeneous in radiance. Store
    // the selected path in scene units across auto-exposure changes.
    value.b.x=packRGBE(p.radiance/max(1e-10,exposure[0]));
    value.b.y=f32tof16(min(W,65504))|(f32tof16(log2(max(1.e-10,p.invGeometry)))<<16);
    // Mass <= 1+8+4*3, age <= 12. Pack camera depth in the high 22
    // bits of an IEEE float so a restored pilot stays within the ray offset.
    uint z=asuint(s.depth)+512;
    value.b.z=(z>>16)|(packOct(s.n)<<16);
    value.b.w=min(31u,uint(r.stream.mass))|(p.age<<5)|(uint(p.environment)<<9)|(z&0xfc00)|(s.kind<<16);
    value.b.w|=uint(s.rough*31+0.5)<<19;
    value.b.w|=uint(saturate(luminance(s.diffuse))*31+0.5)<<24;
    value.b.w|=s.channel<<29;
    return value;
}
float receiverDepth(PackedGI info){return asfloat((info.b.z<<16)|(info.b.w&0xfc00));}
uint historyAge(PackedGI info){return (info.b.w>>5)&15;}
Path unpackGI(PackedGI info) {
    Path p;
    p.environment=(info.b.w&512)!=0;
    uint3 bits=info.a.xyz;
    p.lamps=p.environment?0:((bits.x&127)|((bits.y&127)<<7)|((bits.z&63)<<14));
    p.endpoint=asfloat(p.environment?bits:bits&~uint3(127,127,63));
    p.normal=unpackOct(info.a.w);
    p.radiance=unpackRGBE(info.b.x)*exposure[0];
    p.invGeometry=exp2(f16tof32(info.b.y>>16));
    p.age=historyAge(info);
    return p;
}
bool compatibleGI(PackedGI info,Surface s,bool temporal=false) {
    uint tags=info.b.w;
    if((tags>>29)!=s.channel)return false;
    if(temporal && (abs(s.rough-float((tags>>19)&31)/31)>0.21 ||
                    abs(luminance(s.diffuse)-float((tags>>24)&31)/31)>0.24))return false;
    return consistent(s,receiverDepth(info),info.b.z>>16,(tags>>16)&7,temporal);
}
// Convert the proposal from the old direction's solid angle to that of
// the reconnected path. An environment direction has unit Jacobian.
Connection connect(Surface s,Path p) {
    Connection c;
    if(p.environment){
        c.direction=p.endpoint;
        c.distance=500;
        c.jacobian=c.invGeometry=1;
    } else {
        // Match the origin used by tracePath. Using the unoffset surface
        // changes the angle of close reflections even before any reuse.
        float3 delta=p.endpoint-pathOrigin(s,p.endpoint-s.p);
        float d2=max(1e-8,dot(delta,delta));
        c.distance=sqrt(d2);
        c.direction=delta/c.distance;
        float cosine=dot(-c.direction,p.normal);
        c.invGeometry=d2/max(1e-6,cosine);
        c.jacobian=cosine<=0?0:p.invGeometry/c.invGeometry;
    }
    return c;
}
// Solid-angle shifts become ill-conditioned when the endpoint is close
// compared to the projected pixel footprint. Shift the sampled direction
// across a locally planar receiver instead, retaining a visibility check.
float footprint(Surface s) {
    float2 proj=abs(float2(cam.row[4].x,cam.row[5].y));
    float2 size=2.0*s.depth/max(float2(1,1),proj*params.size*viewport.row[0].xy);
    return max(size.x,size.y);
}
bool visibleConnection(Surface s,Path p,Connection c) {
    // Environment and finite samples often share a wave. Traverse them
    // together, with the same endpoints used by their separate tests.
    float eps=offsetFor(s.p);
    RayDesc ray;
    ray.Origin=pathOrigin(s,c.direction);
    ray.TMin=eps*.5;
    ray.Direction=c.direction;
    ray.TMax=max(eps,c.distance-2*eps);
    if(!p.environment){
        float3 b=p.endpoint+p.normal*min(offsetFor(p.endpoint),c.distance*.1);
        float3 d=b-ray.Origin;
        float len=length(d);
        if(len<eps)return true;
        ray.TMax=max(eps,len-.5*eps);
        ray.Direction=d/len;
    }
    RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> q;
    // A reused connection must see the same faces as traceVertex.
    q.TraceRayInline(scene,RAY_FLAG_CULL_BACK_FACING_TRIANGLES,lightingMode()==11?3:7,ray);
    CHECK_BOUNCE(q,ray,params.size)
    return q.CommittedStatus()==COMMITTED_NOTHING;
}
float pathTarget(float3 response,Path p) {
    return max(0,luminance(response*p.radiance));
}
float pathTarget(Surface s,Path p,float3 direction) {
    return pathTarget(total(bsdf(s,direction)),p);
}
#endif
