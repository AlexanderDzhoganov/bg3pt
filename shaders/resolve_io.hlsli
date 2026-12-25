#define BG3PT_FIBER 31
#define BG3PT_ATLAS 25
#include "direct.hlsli"
#include "gi.hlsli"
#include "air_view.hlsli"
[[vk::binding(18)]] StructuredBuffer<PackedGI> currentGI;
[[vk::binding(19),vk::image_format("r11g11b10f")]] RWTexture2D<float3> diffuse;
[[vk::binding(20),vk::image_format("r11g11b10f")]] RWTexture2D<float3> specular;
[[vk::binding(21),vk::image_format("rgba8")]] RWTexture2D<float4> guideDiffuse;
[[vk::binding(22),vk::image_format("rgba8")]] RWTexture2D<float4> guideSpecular;
[[vk::binding(23),vk::image_format("rgba16f")]] RWTexture2D<float4> guideNormal;
[[vk::binding(24),vk::image_format("r16f")]] RWTexture2D<float> guideDistance;
[[vk::binding(26)]] Texture2D<float3> emission;
// Two uint2 header entries hold a VkDispatchIndirectCommand and a
// pixel count. Split large frames over Y so even a full queue fits the
// Vulkan workgroup-count limits. Each pixel contributes at most one task.
#ifdef BG3PT_REFINE
[[vk::binding(27)]] StructuredBuffer<uint2> work;
#else
[[vk::binding(27)]] RWStructuredBuffer<uint2> work;
#endif
uint workRows() {
    return 1+(params.size.x*params.size.y-1)/(128*32768);
}
float glossyBlend(Surface s) {
    // A one-sided GGX proposal cannot sample the transmitted fiber lobe.
    if(s.kind==5)return 0;
    float a=dot(s.n,s.v)>0 ? 1-smoothstep(0.24,0.34,s.rough) : 0;
    // In the transition band, choose the fresh path with probability
    // sqrt(a) and give it weight sqrt(a) when present. Its mean weight
    // remains a. The reused path always supplies the rest of the weight.
    return (params.flags&256u)!=0 ? sqrt(a) : a;
}
float3 sanitize(float3 x) {
    // A formatted R11G11B10 storage-image conversion may truncate on
    // write. Round to the nearest representable colour before storing it.
    if(!all(isfinite(x)))return 0;
    uint3 f=f32tof16(clamp(x,0,64000));
    const uint3 step=uint3(16,16,32);
    return f16tof32((f+(step>>1))&~(step-1));
}
