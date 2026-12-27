#ifndef BG3PT_OPACITY
#define BG3PT_OPACITY
#include "texcoord.hlsli"
#include "sky_layout.hlsli"
#include "instance_offset.hlsli"
[[vk::binding(BG3PT_ATLAS)]] StructuredBuffer<uint> materialAtlas;
float4 layerRGBA(uint rgba){
    return float4(rgba&255,(rgba>>8)&255,(rgba>>16)&255,rgba>>24)/255.0;
}
float2 groundUV(uint v){return float2((v>>8)&255,v&255)/128.0;}
uint texelAt(uint tri,float2 bary,bool opacityOnly=false){
    uint header=asuint(vertices[tri*3].w);
    uint tile=header>>20;
    if(tile==0){
        if(!coverageHeader(header))return header==BLACK_BLOCKER?0xfe000000u:0xffffffffu;
        // Reflect the second half of a split cell onto the other side
        // of the square. Boundary cells have just one subtriangle.
        float2 grid=saturate(bary)*8;
        uint2 cell=min(uint2(grid),7);
        float2 f=grid-cell;
        if(cell.x+cell.y<7 && f.x+f.y>1)cell=7u-cell;
        uint bit=cell.x+8*cell.y;
        uint mask=asuint(vertices[tri*3+1+(bit>>5)].w);
        bool covered=(mask&(1u<<(bit&31)))!=0;
        if(opacityOnly)return covered?0xfe000000u:0;
        uint3 rgb=uint3(header,header>>6,header>>12)&63;
        rgb=(rgb*255+31)/63;
        return rgb.x|(rgb.y<<8)|(rgb.z<<16)|(covered?0xfe000000u:0);
    }
    float2 uv=float2((header>>10)&1023,header&1023)/1024.0;
    uint dx=asuint(vertices[tri*3+1].w),dy=asuint(vertices[tri*3+2].w);
    if(tile<=1280){
        uv+=deltaUV(dx)*bary.x+deltaUV(dy)*bary.y;
        uint size=tile<=256?256:128;
        uint2 px=uint2(frac(uv)*size);
        uint offset=tile<=256?(tile-1)*65536:(256*65536+(tile-257)*16384);
        return materialAtlas[MATERIAL_START+offset+px.y*size+px.x];
    }
    if(terrainHeaderValid(header)){
        tile=terrainTile(header);
        float2 p=groundUV(header)*(1-bary.x-bary.y)+groundUV(dx)*bary.x+groundUV(dy)*bary.y;
        uint w=tile<=256?256:128;
        uint2 ij=min(uint2(saturate(p)*w),w-1);
        uint start=tile<=256?(tile-1)*65536:(256*65536+(tile-257)*16384);
        uint ground=materialAtlas[MATERIAL_START+start+ij.y*w+ij.x];
        return (ground>>24)==254 ? ground : 0xffffffffu;
    }
    if(tile>1536 && tile<=1792){
        uint mode=(header>>18)&3;
        uv=float2((header>>9)&511,header&511)/512.0+expandDelta(dx)*bary.x+expandDelta(dy)*bary.y;
        uint w=(dx>>20)|((dy>>20)<<12);
        float4 blend=unpackPaint(w,mode)*(1-bary.x-bary.y)+unpackPaint(w>>8,mode)*bary.x+unpackPaint(w>>16,mode)*bary.y;
        uint2 size=uint2(mode==2?85:128,mode==3?256:128);
        uint2 ij=min(uint2(frac(uv)*size),size-1);
        uint index=MATERIAL_START+(tile-1537)*65536+ij.y*256+ij.x;
        float4 combined=lerp(layerRGBA(materialAtlas[index]),layerRGBA(materialAtlas[index+size.x]),blend.x);
        if(mode!=3)combined=lerp(combined,layerRGBA(materialAtlas[index+(mode==2?170:32768)]),blend.y);
        if(mode==1 || mode==2)combined=lerp(combined,layerRGBA(materialAtlas[index+32768+(mode==2?0:128)]),blend.z);
        if(mode==2)combined=lerp(combined,layerRGBA(materialAtlas[index+32768+85]),blend.w);
        if(opacityOnly)return combined.a>=0.5?0xfe000000u:0;
        uint3 c=uint3(saturate(combined.rgb)*255+0.5);
        return c.x|(c.y<<8)|(c.z<<16)|(combined.a>=0.5?0xfe000000u:0);
    }
    uv+=deltaUV(dx)*bary.x+deltaUV(dy)*bary.y;
    // Animated draws store the particle age in the tile ID. The first
    // 16 atlas tiles contain animation cells. Four more hold 16 gradients.
    if(tile>=2048){
        uint frame=tile&15,age=(tile>>4)&127;
        uint2 ij=uint2(frac(uv)*256);
        const uint base=MATERIAL_START;
        uint t=materialAtlas[base+frame*65536+ij.y*256+ij.x];
        uint col=t>>24;
        uint index=base+16*65536+frame*16384+age*128+max(1u,col)-1;
        uint alpha=col && materialAtlas[index]?254:0;
        return (t&0xffffff)|(alpha<<24);
    }
    uint2 ij=uint2(frac(uv)*1024);
    uint index=MATERIAL_START+(tile-1281)*65536+ij.y*32+(ij.x>>5);
    return (materialAtlas[index]&(1u<<(ij.x&31))) ? 0xfe808080u : 0u;
}
float3 texelColor(uint t){
    return float3(t&255,(t>>8)&255,(t>>16)&255)/255.0;
}
// A tagged wall remains solid for direct shadows. For bounced light use
// the two capsules from the depth prepass. The dither band extends half
// a metre on either side of the midpoint. Use its outer limit only when
// leaving the wall, so a cut surface cannot trap all paths behind it.
float4 cutawayControl(uint row){
    uint i=CUTAWAY_START+4*row;
    return asfloat(uint4(materialAtlas[i],materialAtlas[i+1],materialAtlas[i+2],materialAtlas[i+3]));
}
bool insideCutaway(float3 p,float3 origin,float4 end,bool front){
    if(end.w<=.001)return false;
    float3 axis=end.xyz-origin;
    float t=saturate(dot(p,axis)/max(1e-8,dot(axis,axis)));
    float3 v=p-axis*t;
    float radius=.5*end.w+(front?0:.5);
    return dot(v,v)<radius*radius;
}
// A closer hit than the first visible depth failed the camera test.
// Use the captured material directly for every known coverage value.
bool covered(float3 position,uint2 size,uint index,float2 bary,bool indirect=false,bool front=false){
    // Any-hit queries only need alpha and the unknown-coverage sentinel.
    // Delay colour unpacking and three-layer paint until the closest hit.
    uint t=texelAt(index,bary,true);
    // The transmitting sentinel has alpha 1. Only white with alpha
    // 255 means unknown coverage and needs a camera depth lookup.
    if(t!=0xffffffffu)return t>=0x80000000u;
    float z=dot(position,world.row[5].xyz);
    if(asuint(vertices[index*3].w)==CAMERA_CUT){
        if(!indirect)return true;
        float3 eye=cutawayControl(2).xyz;
        float3 offset=cam.row[13].xyz-eye;
        if(dot(offset,offset)>.0001)return true;
        float3 p=position+offset;
        if(insideCutaway(p,eye,cutawayControl(0),front) || insideCutaway(p,eye,cutawayControl(1),front))
            return false;
        if(z<=cam.row[12].x)return z<=0;
    }
    if(z<=cam.row[12].x)return true;
    float2 xy=float2(dot(position,world.row[3].xyz),dot(position,world.row[4].xyz));
    float2 ndc=xy*float2(cam.row[4].x,cam.row[5].y)/z+cam.row[6].xy;
    float2 uv=(0.5+ndc*float2(0.5,-0.5))*viewport.row[0].xy+viewport.row[0].zw;
    if(any(uv<0)||any(uv>=1))return true;
    float first=depth[uint2(uv*size)]*cam.row[12].y;
    return z+max(0.007,0.0015*z)>=first;
}
// Every BLAS uses triangle geometry. In a triangle-only ray query
// the only candidates returned by Proceed are non-opaque triangles.
#define CHECK_VISIBILITY(q,ray,size,accept,bounce) while(q.Proceed()){ \
    if((accept) && \
        covered(ray.Origin+ray.Direction*q.CandidateTriangleRayT(),size,triangleBase(q.CandidateInstanceID())+q.CandidatePrimitiveIndex()+q.CandidateGeometryIndex()*BG3PT_ALPHA_BASE,q.CandidateTriangleBarycentrics(),bounce,q.CandidateTriangleFrontFace()))q.CommitNonOpaqueTriangleHit(); \
}
#define CHECK_CUTOUT_IF(q,ray,size,accept) CHECK_VISIBILITY(q,ray,size,accept,false)
#define CHECK_BOUNCE(q,ray,size) CHECK_VISIBILITY(q,ray,size,true,true)
#define CHECK_CUTOUT(q,ray,size) CHECK_CUTOUT_IF(q,ray,size,true)
#endif
