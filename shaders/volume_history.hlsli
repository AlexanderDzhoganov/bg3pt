#ifndef BG3PT_VOLUME_HISTORY
#define BG3PT_VOLUME_HISTORY

// Flags select valid history (bit 0) and interleaving (bit 1).
// Settling and detail both lie in [0,1] and are shared by all cells.
struct FogFilter { uint flags, frame; float settling, detail; };

// The final 4x4x2 brick can end before its nominal centre. Map
// the shortened interval to one texel when reprojecting history
// and when reconstructing the fine grid from filtered samples.
float3 indirectUVW(float3 location,float3 fine,float3 coarse){
    const float3 span=float3(4,4,2);
    float3 cell=location/span;
    float3 pad=max(0,coarse-.5-(fine-.5)/span);
    cell+=pad*saturate((cell-(coarse-1.5))/(1-pad));
    return cell/coarse;
}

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
bool projectHistory(float3 center,out float3 location,out float scale) {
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
    if(oldExposure[0]<=0)return false;
    scale=exposure[0]/oldExposure[0];
    return scale>0.25 && scale<4;
}
// A coarse indirect sample has a single visible anchor. The motion
// diagnostic compares only positions with a common visible centre.
bool previousPosition(float3 center,out float3 location,out float scale,bool clampToAnchor) {
    if(!projectHistory(center,location,scale))return false;
    float limit=previousEnd[uint2(location.xy)]*255.0+1;
    if(location.z>=limit)return false;
    if(clampToAnchor)location.z=min(location.z,limit-0.5);
    return true;
}
// The lighting filter and motion probe must agree on how much of
// the previous footprint survives a change in visible depth.
float4 sampleHistory(Texture3D<float3> previous,float3 p) {
    float3 texel=repro.row[9].xyz;
    float2 uv=p.xy*texel.xy;
    float4 depth=previousEnd.GatherRed(linearClamp,uv)*255.0+0.5;
    if(all(p.z<=depth))return float4(previous.SampleLevel(linearClamp,p*texel,0),1);
    // A clipped corner must not pull light through a foreground
    // surface. Keep the bilinear weights on the surviving corners
    // instead of snapping the whole footprint to one column.
    float2 base=floor(p.xy-0.5)+0.5;
    float2 f=p.xy-base;
    float3 sum=0;
    float total=0;
    // Gather order is lower left, lower right, upper right, upper left.
    depth=depth.wzxy;
    [unroll]for(uint i=0;i<4;i++){
        float visible=saturate(2*(depth[i]+0.5-p.z));
        if(visible<=0)continue;
        float2 offset=float2(i&1,i>>1);
        float2 w=lerp(1-f,f,offset);
        float3 at=float3(base+offset,min(p.z,depth[i]));
        float weight=w.x*w.y*visible;
        sum+=previous.SampleLevel(linearClamp,at*texel,0)*weight;
        total+=weight;
    }
    // Keep full confidence while at least half the footprint survives.
    // Fade to the current measurement as the last visible taps vanish.
    return float4(sum/max(total,1e-6),saturate(2*total));
}
#endif
