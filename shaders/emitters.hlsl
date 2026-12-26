#include "view.hlsli"
#include "sampling.hlsli"
#include "sources.hlsli"

// Build compact ReSTIR source lists, skipping all probe and reflection
// assignments. Fog density still looks up volume indices after the lights.
// The complete list is also the fallback for overflow and distant paths.
struct Media {
    float4 shape;
    float4 x,y,z;
    float4 data[5];
};
struct GridInfo {
    uint3 dims;
    uint capacity;
    uint points,spots,projectors,volumes;
    float2 stepUV;
    uint bounceGrid;
};
[[vk::push_constant]] ConstantBuffer<GridInfo> cfg;
[[vk::binding(0)]] ConstantBuffer<Lighting> world;
[[vk::binding(1)]] ConstantBuffer<Camera> cam;
[[vk::binding(2)]] ConstantBuffer<Viewport> viewport;
[[vk::binding(3)]] ConstantBuffer<ClusterParameters> grid;
[[vk::binding(4)]] StructuredBuffer<Light> lights;
[[vk::binding(5)]] StructuredBuffer<Projector> projectors;
[[vk::binding(6)]] StructuredBuffer<Media> volumes;
[[vk::binding(7)]] RWStructuredBuffer<uint4> header;
[[vk::binding(8)]] RWStructuredBuffer<uint> list;

struct Bounds { float3 center,extent; };
Bounds bounds(uint3 index){
    float2 uv0=index.xy*cfg.stepUV;
    float2 uv1=min(1,uv0+cfg.stepUV);
    float2 uv=((uv0+uv1)*0.5-viewport.row[0].zw)/viewport.row[0].xy;
    float3 a=world.row[7].xyz,b=world.row[8].xyz,c=world.row[9].xyz;
    float3 ray=cameraRay(uv,a,b,c);
    float2 span=0.25*(uv1-uv0)/viewport.row[0].xy;
    float3 edge=abs(b-a)*span.x+abs(c-a)*span.y;
    float2 depth=exp2((float(index.z)+float2(0,1)-grid.row[30].y)/grid.row[30].x);
    depth.x=index.z==0?cam.row[12].x:depth.x;
    depth.y=index.z+1==cfg.dims.z?cam.row[12].y:depth.y;
    depth/=cam.row[12].y;
    float3 low=min((ray-edge)*depth.x,(ray-edge)*depth.y);
    float3 high=max((ray+edge)*depth.x,(ray+edge)*depth.y);
    Bounds box;
    box.center=(low+high)*0.5;
    box.extent=(high-low)*0.5+0.001;
    return box;
}
bool sphere(Bounds b,float3 p,float radius){
    float3 delta=max(0,abs(p-b.center)-b.extent);
    return dot(delta,delta)<=radius*radius;
}
bool insideBox(Bounds b,float4 x,float4 y,float4 z){
    float4 p=float4(b.center,1);
    float3 center=float3(dot(x,p),dot(y,p),dot(z,p));
    float3 support=float3(dot(abs(x.xyz),b.extent),dot(abs(y.xyz),b.extent),dot(abs(z.xyz),b.extent));
    return all(abs(center-0.5)<=0.5+support);
}
bool inVolume(Bounds b,Media v){
    float3 p=float3(v.x.w,v.y.w,v.z.w);
    if(v.shape.w==0)return sphere(b,p,v.shape.x);
    float3 delta=b.center-p;
    float3 position=float3(dot(v.x.xyz,delta),dot(v.y.xyz,delta),dot(v.z.xyz,delta));
    float3 radius=float3(dot(abs(v.x.xyz),b.extent),dot(abs(v.y.xyz),b.extent),dot(abs(v.z.xyz),b.extent));
    return all(abs(position)<=v.shape.xyz+radius);
}
void append(inout uint n,uint begin,uint stride,uint value){
    if(n<stride)list[begin+n]=value;
    ++n;
}
// Camera-relative light cells grow with distance, with one-metre cells
// near the eye and a 64 m half-extent. Anchor boundaries in level space
// for sub-metre camera movement. Intersections must be conservative.
Bounds bounceBounds(uint index){
    int3 i=int3(index&15,(index>>4)&15,index>>8)-8;
    float3 lo=i*abs(i),hi=(i+1)*abs(i+1);
    Bounds box;
    box.center=(lo+hi)*.5+(round(world.row[6].xyz)-world.row[6].xyz);
    box.extent=(hi-lo)*.5+.002;
    return box;
}
void bounceCell(uint id,uint start,uint lamps){
    Bounds b=bounceBounds(id);
    uint base=start+id*BOUNCE_WORDS;
    uint n=0,points=0,spots=0;
    for(uint k=0;k<lamps;++k){
        float4 p=lights[k].position;
        if(!sphere(b,p.xyz,rcp(max(abs(p.w),1e-8))))continue;
        append(n,base+1,BOUNCE_WORDS-1,k);
        if(k<cfg.points)++points;else ++spots;
    }
    for(uint k=0;k<cfg.projectors;++k){
        Projector p=projectors[k];
        if(insideBox(b,p.rowX,p.rowY,p.rowZ))
            append(n,base+1,BOUNCE_WORDS-1,k);
    }
    // Never use a partial list. A dense cell still has access to every
    // emitter via the complete per-frame list.
    list[base]=n>=BOUNCE_WORDS?0xffffffffu:(points|(spots<<8)|(n<<16));
}
[numthreads(4,4,4)]
void main(uint3 id:SV_DispatchThreadID) {
    if(any(id>=cfg.dims))return;
    uint i=(id.z*cfg.dims.y+id.y)*cfg.dims.x+id.x;
    uint count=cfg.dims.x*cfg.dims.y*cfg.dims.z;
    uint lamps=cfg.points+cfg.spots;
    uint sources=lamps+cfg.projectors;
    uint total=sources+cfg.volumes;
    // Reserve a small part of the index buffer for indirect paths,
    // leaving at least 48 entries per camera cluster. Both grids have
    // disjoint ranges and are generated in this same dispatch.
    uint start=3+total;
    uint remaining=cfg.capacity-start;
    const uint words=BOUNCE_WORDS*BOUNCE_CELLS;
    bool nearGrid=cfg.bounceGrid!=0 && sources>2 && remaining>=words &&
               (remaining-words)/count>=48;
    if(nearGrid){
        for(uint k=i;k<BOUNCE_CELLS;k+=count)bounceCell(k,start,lamps);
        remaining-=words;
    }
    if(i==0){
        list[0]=cfg.points;
        list[1]=cfg.spots;
        // Up to 1023 projectors. The high half points past the complete
        // list and its fog media, or is zero for a camera-only grid.
        list[2]=cfg.projectors|(nearGrid?start<<16:0);
    }
    for(uint j=i;j<total;j+=count)
        list[3+j]=j<lamps?j:(j<sources?j-lamps:j-sources);
    uint stride=remaining/count;
    uint begin=start+(nearGrid?words:0)+i*stride;
    uint n=0,points=0,spots=0,tag=0;
    Bounds b=bounds(id);
    for(uint k=0;k<lamps;++k){
        float4 p=lights[k].position;
        if(!sphere(b,p.xyz,rcp(max(abs(p.w),1e-8))))continue;
        append(n,begin,stride,k);
        tag=addEmitter(tag,emitterIdentity(k,lights[k],world.row[6].xyz));
        if(k<cfg.points)++points;else ++spots;
    }
    for(uint k=0;k<cfg.projectors;++k){
        Projector p=projectors[k];
        if(insideBox(b,p.rowX,p.rowY,p.rowZ)){
            append(n,begin,stride,k);
            tag=addEmitter(tag,emitterIdentity(k,p));
        }
    }
    uint projectionCount=n-points-spots;
    uint mediumStart=n;
    for(uint k=0;k<cfg.volumes;++k)
        if(inVolume(b,volumes[k]))append(n,begin,stride,k);
    uint media=n-mediumStart;
    if(n>stride){
        begin=3;
        points=cfg.points;
        spots=cfg.spots;
        projectionCount=cfg.projectors;
        media=cfg.volumes;
        // The global list may still be under construction by other
        // invocations. Its light slots are consecutive by type.
        tag=0;
        [loop] for(uint j=0;j<lamps;++j)
            tag=addEmitter(tag,emitterIdentity(j,lights[j],world.row[6].xyz));
        [loop] for(uint j=0;j<projectionCount;++j)
            tag=addEmitter(tag,emitterIdentity(j,projectors[j]));
    }
    tag=addEmitter(tag,listIdentity(points,spots,projectionCount));
    header[i]=uint4(begin,points|(spots<<12),projectionCount|(media<<10),EMITTER_GRID|(hash32(tag)&65535u));
}
