#ifndef BG3PT_AIR_VIEW
#define BG3PT_AIR_VIEW
#ifdef BG3PT_FORWARD
[[vk::binding(8,7)]] Texture3D<float4> viewAir;
[[vk::binding(9,7)]] SamplerState airSampler;
#else
[[vk::binding(28)]] Texture3D<float4> viewAir;
[[vk::binding(29)]] SamplerState airSampler;
#endif
// Radiance and extinction occupy two disjoint ranges. Keep coordinates
// on the centres of their end slices to avoid filtering across the seam.
float3 airLookup(uint2 pixel,float d,out float3 transmission) {
    transmission=1;
    if((params.flags&8)==0 || world.row[15].x<=0 || lightingMode()==14)return 0;
    float2 uv=((pixel+0.5)/float2(params.size)-viewport.row[0].zw)/viewport.row[0].xy;
    float z=pow(saturate(d/cam.row[12].y),1.0/3.0)*31.0;
    transmission=viewAir.SampleLevel(airSampler,float3(uv,(z+32.5)/64.0),0).rgb;
    return viewAir.SampleLevel(airSampler,float3(uv,(z+0.5)/64.0),0).rgb;
}
#endif
