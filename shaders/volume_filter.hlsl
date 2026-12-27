#include "sources.hlsli"
#include "view.hlsli"

struct Reprojection { float4 row[12]; };
[[vk::binding(0)]] ConstantBuffer<ClusterParameters> grid;
[[vk::binding(1)]] ConstantBuffer<Reprojection> repro;
[[vk::binding(2)]] ConstantBuffer<Viewport> viewport;
[[vk::binding(3)]] Texture3D<float4> incident;
[[vk::binding(4)]] Texture3D<float3> previous;
[[vk::binding(5)]] Texture2D<float> endSlice;
[[vk::binding(6)]] Texture2D<float> previousEnd;
[[vk::binding(7)]] StructuredBuffer<float> exposure;
[[vk::binding(8)]] StructuredBuffer<float> oldExposure;
[[vk::binding(9)]] SamplerState linearClamp;
[[vk::binding(10),vk::image_format("r11g11b10f")]] RWTexture3D<float3> scattering;
[[vk::binding(11)]] Texture3D<float4> indirect;

#include "volume_history.hlsli"
[[vk::push_constant]] ConstantBuffer<FogFilter> config;
#include "beam.hlsli"

float3 accumulate(float3 L,float3 center,float2 offset) {
    float3 location;
    float scale;
    if(!projectHistory(center,location,scale))return L;
    // A subpixel projection jitter on a fixed camera must not repeatedly
    // blur an otherwise stationary beam through the trilinear history.
    float3 motion=abs(location-center);
    bool still=(config.flags&2) && all(motion<float3(.16,.16,.001));
    // At a fixed texel centre only one column contributes. During
    // motion the nearest column can be hidden even though its
    // neighbours still have valid light at the projected depth.
    float4 old;
    [branch] if(still){
        if(center.z>=previousEnd[uint2(center.xy)]*255.0+1)return L;
        old=float4(previous[uint3(center)],1);
    }else old=sampleHistory(previous,location);
    if(!all(isfinite(old)))return L;
    float3 prior=old.rgb*scale;
    float weight=lerp(0.11,0.158,config.settling);
    // Each depth slice traces one corner of each 2x2 tile per frame.
    // On a steady view trust the actual measurement more than the
    // one-axis and diagonal interpolations. The corners rotate every
    // four frames. A bright and a shadowed draw must see the
    // same weight. Scaling by the difference divided by the sum
    // favored dark samples and dimmed partially visible shafts.
    if(still && config.detail>0){
        float2 corner=frac(center.xy*0.5)*2-1;
        float agreement=dot(corner,offset);
        float update=agreement>.25?.11:(agreement<-.25?.015:.035);
        weight=lerp(weight,update,config.detail);
    }
    return lerp(prior,L,weight+(1-old.a)*(1-weight));
}
[numthreads(8,4,4)]
void main(uint3 id:SV_DispatchThreadID) {
    uint3 size,field,coarse;
    scattering.GetDimensions(size.x,size.y,size.z);
    if(any(id>=size))return;
    float2 beam=0;
    if(config.flags&2) {
        uint2 first=id.xy&~1u;
        uint4 ends=uint4(round(endSlice.GatherRed(linearClamp,(first+1.0)/size.xy).wzxy*255));
        uint2 corner=id.xy-first;
        uint at=corner.x+2*corner.y;
        if(id.z>ends[at])return;
        uint2 planned=min(first+beamCorner(config.frame,id.z),size.xy-1)-first;
        uint sampleAt=openCorner(planned.x+2*planned.y,id.z,ends);
        // Keep the regular tent for interpolation. If this column got
        // a redirected ray, use its exact centre and measurement weight.
        beam=float2(at==sampleAt?corner:planned)-.5;
    }else if(id.z>uint(round(endSlice[id.xy]*255)))return;
    incident.GetDimensions(field.x,field.y,field.z);
    float3 center=float3(id)+0.5;
    // Reconstruct radiance from a small tent on the incident grid. W
    // marks valid samples, so a clipped neighbouring column contributes
    // neither light nor weight. This also covers newly exposed pixels
    // whose history is unavailable during a pan.
    float3 uvw=center/float3(2*field.xy,field.z);
    float4 sample;
    if(config.flags&2) {
        // Account for the measured corner when reconstructing. A sample
        // at this texel's exact centre passes through at full weight.
        float2 coord=(center.xy-beam)*.5;
        sample=incident.SampleLevel(linearClamp,float3(coord/field.xy,uvw.z),0);
        if(sample.w<=0)sample=incident[uint3(id.xy/2,id.z)];
    }else{
        float3 radius=float3(0.45/field.xy,0);
        sample=incident.SampleLevel(linearClamp,uvw,0)*12;
        sample+=incident.SampleLevel(linearClamp,uvw+radius,0);
        sample+=incident.SampleLevel(linearClamp,uvw-radius,0);
        radius.x=-radius.x;
        sample+=incident.SampleLevel(linearClamp,uvw+radius,0);
        sample+=incident.SampleLevel(linearClamp,uvw-radius,0);
    }
    float3 L=sample.xyz/max(sample.w,0.001);
    // The indirect estimate varies more slowly with position than
    // sun visibility. Blend adjacent depth slabs before normalizing.
    indirect.GetDimensions(coarse.x,coarse.y,coarse.z);
    float3 dz=float3(0,0,1.2);
    float3 nearTap=indirectUVW(center-dz,size,coarse);
    float3 farTap=indirectUVW(center+dz,size,coarse);
    float4 gi=indirect.SampleLevel(linearClamp,nearTap,0)+indirect.SampleLevel(linearClamp,farTap,0);
    L+=gi.rgb/max(gi.w,0.001);
    bool reuse=(config.flags&1) && repro.row[9].w==0;
    if(reuse)L=accumulate(L,center,beam);
    // Truncating R11G11B10 at every history step progressively removes
    // energy, especially from blue. Round before the formatted write.
    uint3 bits=f32tof16(clamp(L,0,64000));
    const uint3 step=uint3(16,16,32);
    // A small history update can be less than half a packed step every
    // frame. Cycle the rounding threshold, sharing it across channels
    // and staggering it across adjacent cells and depth slices. Each
    // corner of the four-frame beam cycle visits all 32 thresholds.
    uint phase=dot(id,uint3(13,17,7))+11*config.frame+7*(config.frame>>2);
    uint3 offset=reuse?(((phase&31)*step)>>5):(step>>1);
    scattering[id]=f16tof32((bits+offset)&~(step-1));
}
