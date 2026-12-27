#ifndef BG3PT_VOLUME_HISTORY
#define BG3PT_VOLUME_HISTORY

// Flags select valid history (bit 0) and interleaving (bit 1).
// Settling and detail both lie in [0,1] and are shared by all cells.
struct FogFilter { uint flags, frame; float settling, detail; };

// Both fields share the same camera transform. Keep the reprojection in
// full-grid units. A coarser tile can be partial at the viewport edge.
float distanceAt(float slice){
    float4 a=grid.row[23],b=grid.row[24],c=grid.row[25];
    return slice<=a.y ? b.x*(slice-a.w):c.y*(exp2(c.x*slice)-b.w);
}
float previousSlice(float distance){
    float4 a=repro.row[5],b=repro.row[6];
    return distance<=a.x ? a.z*distance+a.w:b.y*log2(max(b.z*distance+b.w,1e-8));
}
bool previousPosition(float3 center,out float3 location,out float scale) {
    location=0;
    scale=0;
    float2 uv=center.xy*repro.row[8].xy;
    float2 ndc=((uv-viewport.row[0].zw)/viewport.row[0].xy-0.5)*float2(2,-2);
    float4 z=repro.row[4];
    float deviceZ=z.x+z.y/max(1e-10,distanceAt(center.z));
    float4 prev=repro.row[0]*ndc.x+repro.row[1]*ndc.y+repro.row[2]*deviceZ+repro.row[3];
    if(prev.w<=0 || prev.z>prev.w)return false;
    float3 q=prev.xyz/prev.w;
    float2 screen=(q.xy*float2(0.5,-0.5)+0.5)*repro.row[11].xy+repro.row[11].zw;
    float slice=previousSlice(z.w/max(q.z-z.z,1e-12));
    location=float3(screen/repro.row[8].xy,slice);
    if(!all(location>=0) || !all(location*repro.row[9].xyz<1) || !(slice>0))return false;
    float limit=previousEnd[uint2(location.xy)]*255.0+1;
    if(slice>=limit || oldExposure[0]<=0)return false;
    location.z=min(slice,limit-0.5);
    scale=exposure[0]/oldExposure[0];
    return scale>0.25 && scale<4;
}
float3 previousSamplePoint(float3 location) {
    float3 texel=repro.row[9].xyz;
    float2 uv=location.xy*texel.xy;
    // At depth discontinuities do not filter samples from behind a wall.
    float4 ends=previousEnd.GatherRed(linearClamp,uv);
    float minimum=min(min(ends.x,ends.y),min(ends.z,ends.w))*255.0;
    if(location.z>minimum+0.5)uv=(floor(location.xy)+0.5)*texel.xy;
    return float3(uv,location.z*texel.z);
}
#endif
