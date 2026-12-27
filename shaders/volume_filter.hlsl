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

float3 sampleHistory(float3 p) {
    float3 texel=repro.row[9].xyz;
    float2 uv=p.xy*texel.xy;
    float4 depth=previousEnd.GatherRed(linearClamp,uv)*255.0+0.5;
    if(all(p.z<=depth))return previous.SampleLevel(linearClamp,p*texel,0);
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
        if(p.z>depth[i]+0.5)continue;
        float2 offset=float2(i&1,i>>1);
        float2 w=lerp(1-f,f,offset);
        float3 at=float3(base+offset,min(p.z,depth[i]));
        sum+=previous.SampleLevel(linearClamp,at*texel,0)*(w.x*w.y);
        total+=w.x*w.y;
    }
    // previousPosition already accepted the centre column.
    return sum/max(total,0.001);
}

float3 accumulate(float3 L,float3 center,uint2 extent) {
    float3 location;
    float scale;
    if(!previousPosition(center,location,scale))return L;
    // A subpixel projection jitter on a fixed camera must not repeatedly
    // blur an otherwise stationary beam through the trilinear history.
    float3 motion=abs(location-center);
    bool still=(config.flags&2) && all(motion<float3(.16,.16,.001));
    if(still)location=center;
    float3 old=sampleHistory(location);
    if(!all(isfinite(old)))return L;
    float3 prior=old*scale;
    float weight=lerp(0.11,0.158,config.settling);
    // Each depth slice traces one corner of each 2x2 tile per frame.
    // On a steady view trust the actual measurement more than the
    // one-axis and diagonal interpolations. The corners rotate every
    // four frames. Large light changes retain the regular response.
    if(still && config.detail>0){
        float2 offset=beamOffset(config.frame,uint(center.z));
        // A partial tile always measures its lone row or column.
        float2 corner=frac(center.xy*0.5)*2-1;
        if((extent.x&1) && uint(center.x)+1==extent.x)corner.x=offset.x;
        if((extent.y&1) && uint(center.y)+1==extent.y)corner.y=offset.y;
        float agreement=dot(corner,offset);
        float update=agreement>.25?0.11:(agreement<-.25?0.015:0.035);
        const float3 Y=float3(.2126,.7152,.0722);
        float a=dot(L,Y),b=dot(prior,Y);
        float change=abs(a-b)/max(.001,a+b);
        weight=lerp(weight,update,config.detail*(1-smoothstep(.285,.65,change)));
    }
    return lerp(prior,L,weight);
}
[numthreads(8,4,4)]
void main(uint3 id:SV_DispatchThreadID) {
    uint3 size,field,coarse;
    scattering.GetDimensions(size.x,size.y,size.z);
    if(any(id>=size) || id.z>uint(round(endSlice[id.xy]*255)))return;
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
        float2 offset=beamOffset(config.frame,id.z);
        float2 coord=(center.xy-offset)*.5;
        // The last texel of an odd grid has a one-wide footprint.
        if(id.x+1==size.x && (size.x&1))coord.x=field.x-0.5;
        if(id.y+1==size.y && (size.y&1))coord.y=field.y-0.5;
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
    float3 c=center/float3(4*coarse.xy,2*coarse.z);
    float3 dz=float3(0,0,0.6/coarse.z);
    float4 gi=indirect.SampleLevel(linearClamp,c-dz,0)+indirect.SampleLevel(linearClamp,c+dz,0);
    L+=gi.rgb/max(gi.w,0.001);
    if((config.flags&1) && repro.row[9].w==0)
        L=accumulate(L,center,size.xy);
    // Truncating R11G11B10 at every history step progressively removes
    // energy, especially from blue. Round before the formatted write.
    uint3 bits=f32tof16(clamp(L,0,64000));
    const uint3 step=uint3(16,16,32);
    scattering[id]=f16tof32((bits+(step>>1))&~(step-1));
}
