#define BG3PT_ATLAS 7,7
// The interface is turned into a function by the material adapter. Inputs
// come from the original shader immediately before its lighting block.
#define BG3PT_FORWARD 1
#include "gi.hlsli"
#include "bounce.hlsli"
#include "air_view.hlsli"
[[vk::binding(3,7)]] StructuredBuffer<uint4> diEven;
[[vk::binding(4,7)]] StructuredBuffer<uint4> diOdd;
[[vk::binding(5,7)]] StructuredBuffer<PackedGI> giEven;
[[vk::binding(6,7)]] StructuredBuffer<PackedGI> giOdd;

float3 main(float3 position:TEXCOORD0, float3 normal:TEXCOORD1, float3 albedo:TEXCOORD2,
            float3 reflectance:TEXCOORD3, float roughness:TEXCOORD4):SV_Target {
    if(params.mode==14)return 0;
    Surface s=(Surface)0;
    s.p=position;
    s.n=safeNormal(normal);
    s.v=safeNormal(-position);
    s.diffuse=saturate(albedo);
    s.f0=saturate(reflectance);
    s.rough=clamp(roughness,0.07,1);
    s.depth=viewDepth(position);
    uint2 pixel;
    project(position,pixel);
    uint idx=pixel.y*params.size.x+pixel.x;
    uint rng=hash32(idx+hash32(params.frame+17));
    float3 value=0;
    bool odd=(params.frame&1)!=0;
    if(params.mode!=7){
        Cell c=cellAt(pixel,s.depth);
        DI direct=initialDI(s,c,params.candidates,rng);
        if(c.count>params.candidates) {
            uint4 di=odd?diOdd[idx]:diEven[idx];
            combineDI(direct,s,c,directTag(c,s),di,1,false,rng);
        }
        value=total(shadeDI(s,direct,rng));
    }
    if(params.mode!=6) {
        GI r=initialGI(s,rng);
        uint t=tileIndex(tileOf(pixel));
        PackedGI other;
        if(odd)other=giOdd[t];else other=giEven[t];
        float W=f16tof32(other.b.y&65535);
        bool reused=false;
        if(W>0){
            Path p=unpackGI(other);
            Connection k=connect(s,p);
            if(k.jacobian>0.18 && k.jacobian<5.5) {
                float target=pathTarget(s,p,k.direction);
                if(choose(r.stream,target,target*W*k.jacobian,1,rng)){
                    reused=true;
                    r.path=p;
                }
            }
        }
        float weight=finalize(r.stream);
        if(weight>0){
            Connection k=connect(s,r.path);
            if(!reused || unblocked(s,k.direction,k.distance))
                value+=total(bsdf(s,k.direction))*r.path.radiance*weight;
        }
    }
    float3 T;
    float3 haze=airLookup(pixel,s.depth,T);
    value=value*T+haze;
    return all(isfinite(value))?clamp(value,0,64000):0;
}
