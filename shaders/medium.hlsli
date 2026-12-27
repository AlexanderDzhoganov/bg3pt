#ifndef BG3PT_MEDIUM_COMMON
#define BG3PT_MEDIUM_COMMON
float distanceAt(float slice){
    float4 a=grid.row[23],b=grid.row[24],c=grid.row[25];
    return slice<=a.y ? b.x*(slice-a.w):c.y*(exp2(c.x*slice)-b.w);
}

// A subcell offset below one can still round up to the next column
// after translation. Keep jitter and relocated samples below the upper
// edge, whose coordinates are always positive integers.
float2 insideFootprint(float2 p,float2 end) {
    return min(p,asfloat(asuint(end)-1));
}

// One path proposal per 4 x 4 x 4 block of the full scattering grid.
uint3 probeExtent() { return uint3(params.tiles,params.strideX); }
uint probeIndex(uint3 cell) { return cell.x+params.tiles.x*(cell.y+params.tiles.y*cell.z); }
// The last screen tile can be partial. At 3840 across, 427 columns
// represent 426 2/3 nine-pixel tiles. Reprojection uses the unpadded
// pixel pitch. Stretching the grid to the texture extent makes light
// drift even with a stationary camera.
float2 froxelUV(float2 xy,uint2 size) {
    float2 step=grid.row[22].w*params.size.y/float2(params.size);
    if(any(step*size<0.99999)||any(step*(size-1)>=1))step=1.0/size;
    return saturate(xy*step);
}
float3 froxelRay(float2 uv) {
    float2 screen=(uv-viewport.row[0].zw)/viewport.row[0].xy;
    return cameraRay(screen,world.row[7].xyz,world.row[8].xyz,world.row[9].xyz);
}

float3 localScattering(Surface s,Cell cell,float3 forward,float g,float radius2,inout uint rng){
    // Local sources carry independent volume controls. A unit magnitude
    // disables scattering. A negative projector control (or a negative
    // distance bias on a point source) selects isotropic scattering.
    uint n=min(cell.count,params.candidates);
    if(n==0)return 0;
    float stride=float(cell.count)/n;
    float rotation=random01(rng);
    Stream r=(Stream)0;
    r.mass=1;
    Incident selected=(Incident)0;
    [loop] for(uint i=0;i<n;++i){
        uint key=keyAt(cell,lightSlot(cell.count,n,i,rotation,stride));
        uint idx=key&65535;
        float gain,anisotropy;
        if(key>=PROJECTOR){
            if(idx>=params.projectorCount)continue;
            float medium=projectors[idx].medium;
            gain=abs(medium)-1;
            anisotropy=medium<0?0:g;
        }else{
            if(idx>=params.lightCount)continue;
            gain=abs(lights[idx].exposure)-1;
            anisotropy=lights[idx].bias<0?0:g;
        }
        if(gain<=0)continue;
        Incident l=evaluateLight(s,key,radius2,true);
        l.radiance*=gain*phase(l.l,forward,anisotropy);
        float t=luminance(l.radiance);
        if(choose(r,t,t*stride,0,rng))selected=l;
    }
    if(r.sum>0)
        return selected.radiance*(finalize(r)*visibility(s,selected));
    return 0;
}
#endif
