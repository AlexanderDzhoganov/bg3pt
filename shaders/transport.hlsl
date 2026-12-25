// Sparse Monte Carlo reference. Run only on a requested lighting capture.
// Reuse the resolve descriptors, replacing the previous GI input with a disjoint
// section of the diagnostic buffer. Never write image or history contents.
#define BG3PT_TRANSPORT
#include "resolve_io.hlsli"
#include "bounce.hlsli"

[[vk::binding(30)]] RWStructuredBuffer<float4> transport;
static const uint lanes=64*36;
static const uint start=516+128+1+12*lanes;
static const uint paths=32;

static const uint peaks=start+6*lanes;

[numthreads(8,4,1)]
void main(uint3 t:SV_DispatchThreadID) {
    uint i=t.y*64+t.x;
    uint2 pixel=min(params.size-1,uint2((t.xy+0.5)*params.size/float2(64,36)));
    if(t.z!=0){
        uint4 xy=uint4(transport[peaks+i]);
        pixel=t.z==1?xy.xy:xy.zw;
        if(any(pixel>=params.size))return;
    }
    Surface s=surfaceAt(pixel);
    if(sky(s)||s.kind==1)return;
    // Replay the exact per-pixel direct proposal and visibility RNG. Undo
    // the skin demodulation used for the game's separable subsurface pass.
    uint idx=pixel.y*params.size.x+pixel.x;
    uint rng=hash32(idx+hash32(params.frame));
    Lobes di=directLighting(s,pixel,rng);
    if(params.mode==7)di=(Lobes)0;
    float3 T;
    float3 air=airLookup(pixel,s.depth,T);
    float3 baseLight=di.diffuse*T+air;
    float3 baseSpec=di.specular*T;
    float3 skin=s.kind==3?max(0.015,s.diffuse):1;
    float3 observed=diffuse[pixel]*skin;
    if(t.z!=0){
        // Replay the winning channel. Retain the raw units so the sum
        // can be cross-checked against the extrema even on skin.
        bool spec=t.z==2;
        float3 rgb=spec?specular[pixel]:diffuse[pixel];
        uint j=rgb.x>=max(rgb.y,rgb.z)?0u:(rgb.y>=rgb.z?1u:2u);
        float direct=spec?baseSpec[j]:di.diffuse[j]*T[j]/skin[j];
        float aerial=spec?0:air[j]/skin[j];
        uint offset=peaks+(1+3*(t.z-1))*lanes+i;
        transport[offset]=float4(direct,rgb[j]-direct-aerial,aerial,spec?1:skin[j]);
        transport[offset+lanes]=float4(s.kind,s.rough,s.depth,j);
        // A neighbour or a fresh reflection may have been used instead.
        // Mark only a pilot's own estimate as such.
        if(params.mode!=6) {
            uint2 tile=tileOf(pixel);
            PackedGI info=currentGI[tileIndex(tile)];
            Path p=unpackGI(info);
            float weight=f16tof32(info.b.y&65535);
            transport[offset+2*lanes]=float4(all(pilotPixel(tile)==pixel),p.age,weight,luminance(p.radiance));
        }
        return;
    }
    // Take signed residuals to avoid biasing the average upward after
    // R11G11B10 rounding. Pure direct mode checks how much error remains.
    transport[start+i]=float4(luminance(total(di)*T),luminance(observed-baseLight),
                              luminance(specular[pixel]-baseSpec),luminance(air));
    float4 reference=0;
    float3 skyInfo=0;
    float sun=luminance(total(bsdf(s,world.row[0].xyz))*solarPower(s.p)*T);
    rng=hash32(idx^hash32(779u+params.frame));
    [loop] for(uint j=0;j<paths;++j) {
        float pdf;
        float3 l=sampleDirection(s,pdf,rng);
        if(pdf<=1e-9)continue;
        // These paths never consult a reservoir or a neighbour. Assess
        // diffuse and specular separately for the sky and finite geometry.
        Path path=tracePath(s,l,rng);
        float3 sky=skyRadiance(l);
        float cosineWeight=saturate(dot(s.n,l))*INV_PI/pdf;
        skyInfo+=float3(luminance(sky),path.environment?luminance(sky):0,
                         path.environment?1:0)*cosineWeight;
        Lobes f=weighted(bsdf(s,l),T*path.radiance/pdf);
        float2 value=float2(luminance(f.diffuse),luminance(f.specular));
        reference+=path.environment?float4(value.x,0,value.y,0):float4(0,value.x,0,value.y);
    }
    transport[start+lanes+i]=reference/paths;
    transport[start+2*lanes+i]=float4(skyInfo/paths,sun);
    transport[start+3*lanes+i]=float4(s.f0,paths);
}
