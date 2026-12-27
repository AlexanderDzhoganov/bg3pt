#ifndef BG3PT_DIRECT
#define BG3PT_DIRECT
#include "lights.hlsli"
[[vk::binding(16)]] StructuredBuffer<uint4> prevDI;
[[vk::binding(17)]] RWStructuredBuffer<uint4> nextDI;

void reuseDI(inout DI r,Surface s,Cell c,uint tag,int2 p,uint cap,inout uint rng) {
    if(!inside(p))return;
    uint4 old=prevDI[uint(p.y)*params.size.x+uint(p.x)];
    combineDI(r,s,c,tag,old,cap,true,rng);
}
Lobes directLighting(Surface s,uint2 pixel,inout uint rng) {
    Cell c=cellAt(pixel,s.depth);
    uint budget=standardResolve?4u:params.candidates;
    uint spatial=standardResolve?1u:params.spatial;
    DI r=initialDI(s,c,budget,rng);
    // If every local emitter is in the new reservoir, the selection
    // already follows the full target distribution. Reusing an older
    // subset adds no coverage and can carry stale support across a change.
    bool sampled=c.count>budget;
    uint tag=sampled?directTag(c,s):0;
    if(params.history!=0 && tag!=0) {
        int2 p=previousPixel(pixel);
        reuseDI(r,s,c,tag,p,10,rng);
        [loop] for(uint j=0;j<spatial;++j) {
            int2 offset=int2(round(uniformDisk(random2(rng))*8));
            reuseDI(r,s,c,tag,p+offset,3,rng);
        }
    }
#ifndef BG3PT_TRANSPORT
    uint idx=pixel.y*params.size.x+pixel.x;
    // Keep diagnostic IDs for fully enumerated cells. They cannot
    // propose newly visible emitters when the cell expands.
    uint receiver=packOct(s.n)|(s.kind<<16)|(tag<<19);
    uint weight=sampled?asuint(finalize(r.stream)):0;
    // A longer list may alias the hint. Verify the complete typed ID
    // or search the list before accepting a previous sample.
    uint hint=sampled?(r.slot&63)<<18:0;
    nextDI[idx]=uint4(hint|r.key|(uint(min(255.0,r.stream.mass))<<24),weight,asuint(s.depth),receiver);
#endif
    return shadeDI(s,r,rng);
}
#endif
