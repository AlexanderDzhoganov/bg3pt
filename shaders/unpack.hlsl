#include "view.hlsli"
#include "texcoord.hlsli"
[[vk::binding(0)]] RWStructuredBuffer<float4> positions;
[[vk::binding(1)]] ConstantBuffer<Lighting> light;
[[vk::binding(2)]] ConstantBuffer<Camera> cam;
[[vk::binding(3)]] StructuredBuffer<float2> coords;
[[vk::binding(4)]] StructuredBuffer<uint4> ranges;
[[vk::binding(5)]] StructuredBuffer<float4> captured;
// Four counters followed by the world position and validity of one
// vertex per group, recorded when the hierarchy was last rebuilt.
[[vk::binding(6)]] RWByteAddressBuffer anchors;
struct Bounds {uint triangles,capacity,masked,extra,base,count,monitor,stableEnd,stableOpaque,traceSlots,windTriangles,allRanges;};
[[vk::push_constant]] ConstantBuffer<Bounds> limit;

[numthreads(128,1,1)]
void main(uint3 tid:SV_DispatchThreadID) {
    uint t=tid.x+tid.y*(32768*128);
    uint primary=limit.capacity+limit.extra;
    if(t>=primary+limit.windTriangles)return;
    bool wind=t>=primary;
    bool cutout=t>=limit.capacity;
    bool valid=wind || (cutout?t-limit.capacity<limit.masked:t<limit.triangles);
    if(wind)t-=primary;
    else if(cutout)t=limit.base+t-limit.capacity;
    uint3 tex=0;
    uint source=t;
    if(valid && (wind || limit.count>0)){
        uint lo=wind?limit.count:0,end=wind?limit.allRanges:limit.count,hi=end;
        while(lo<hi){
            uint m=(lo+hi)>>1;
            if(t<ranges[m].x)hi=m;
            else lo=m+1;
        }
        if(lo<end){
            uint4 range=ranges[lo];
            if(range.y==0xffffffffu){
                // Removed since this BLAS was built. Collapse in place, so
                // the refitted bounding boxes do not stretch to the camera.
                // All triangle positions are finite, including padding.
                float4 p=float4(positions[t*3].xyz,0);
                [unroll] for(uint j=0;j<3;j++)positions[t*3+j]=p;
                return;
            }
            source+=range.z;
            // The final word of a wind interval shifts its entire range
            // into a persistent BLAS. These intervals have no padding.
            if(wind)t+=range.w;
            else valid=t<range.w;
            if(valid && range.y==MAP_TILE)
                tex=uint3(asuint(coords[source*3]),asuint(coords[source*3+1].x));
            else if(valid && range.y!=0)tex=encodeUV(range.y,coords[source*3],coords[source*3+1],coords[source*3+2]);
        }
    }
    // Keep the vertex order (including back faces). Finite degenerate padding
    // keeps the primitive count compatible with future UPDATE operations.
    float3 a=light.row[7].xyz,b=light.row[8].xyz,c=light.row[9].xyz;
    float3 dx=(b-a)*0.25,dy=(c-a)*0.25;
    float3 z=a+dx+dy;
    float invFar=rcp(cam.row[12].y);
    // Reject the whole triangle when a vertex is unusable. Moving just
    // one corner to the camera creates a long, spurious occluder.
    float3 pos[3];
    [unroll] for(uint j=0;j<3;j++){
        uint i=source*3+j;
        float4 clip=valid?captured[i]:0;
        float3 p=(dx*clip.x+dy*clip.y+z*clip.w)*invFar;
        valid=valid && all(isfinite(p)) && clip.z!=0 && abs(clip.w)<=cam.row[12].y*2;
        pos[j]=p;
    }
    // Detailed diagnostic sampling includes narrow ranges between the
    // normal anchors. Compare centroids so long edges are visible too.
    bool dense=(limit.monitor&4u)!=0;
    if(!wind && limit.monitor!=0 && (cutout?t<limit.stableEnd:t<limit.stableOpaque) && (t&(dense?7u:127u))==0){
        uint slot=t>>(dense?3u:7u);
        uint address=16+limit.traceSlots*4+slot*16;
        float3 samplePos=dense?(pos[0]+pos[1]+pos[2])*(1.0/3.0):pos[0];
        float3 p=valid?samplePos+cam.row[13].xyz:0;
        if((limit.monitor&3u)==1){
            anchors.Store4(address,asuint(float4(p,valid?1:0)));
        }else{
            float4 ref=asfloat(anchors.Load4(address));
            bool active=ref.w>0.5;
            if(active!=valid){
                anchors.InterlockedAdd(valid?8:12,1u);
                if(limit.traceSlots)anchors.Store(16+slot*4,valid?3u:4u);
            }else if(valid){
                float3 delta=p-ref.xyz;
                float r2=dot(delta,delta);
                if(r2>2.25){
                    anchors.InterlockedAdd(r2>64?4:0,1u);
                    if(limit.traceSlots)anchors.Store(16+slot*4,r2>64?2u:1u);
                }
            }
        }
    }
    [unroll] for(uint k=0;k<3;k++){
        positions[t*3+k]=float4(valid?pos[k]:0,asfloat(tex[k]));
    }
}
