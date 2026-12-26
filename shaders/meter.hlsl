// BG3 adapts exposure before Ray Reconstruction. Logarithms give
// individual black Monte Carlo samples disproportionate influence.
// Estimate linear luminance over small neighbourhoods first. Keep the
// metering rectangle, grid and EV convention used by the adaptation pass.
struct Window { float4 rect; };
struct Meter { uint level; };
[[vk::push_constant]] ConstantBuffer<Meter> params;
[[vk::binding(0)]] ConstantBuffer<Window> window;
[[vk::binding(1)]] StructuredBuffer<float> exposure;
[[vk::binding(2)]] Texture2D<float3> scene;
[[vk::binding(3)]] SamplerState bilinear;
[[vk::binding(4),vk::image_format("r16f")]] RWTexture2D<float> outputEV;

groupshared float radiance[64];
groupshared float stops[16];

[numthreads(8,8,1)]
void main(uint2 pixel:SV_DispatchThreadID, uint2 tile:SV_GroupID,
          uint2 cell:SV_GroupThreadID, uint lane:SV_GroupIndex) {
    uint2 size;
    scene.GetDimensions(size.x,size.y);
    float2 edge=0.5/float2(size);
    float2 uv=window.rect.xz+window.rect.yw*(float2(pixel)/512);
    float3 colour=scene.SampleLevel(bilinear,clamp(uv,edge,1-edge),0);
    float Y=dot(max(0,colour),float3(0.2126,0.7152,0.0722));
    radiance[lane]=isfinite(Y)?Y:0;
    GroupMemoryBarrierWithGroupSync();

    uint side=1u<<clamp(params.level,1u,3u);
    uint bins=8/side;
    if(all(cell<bins)) {
        uint first=side*(8*cell.y+cell.x);
        float sum=0;
        [loop] for(uint j=0;j<side;++j)
            [loop] for(uint i=0;i<side;++i)
                sum+=radiance[first+8*j+i];
        float sceneLuminance=sum/(side*side*max(1e-8,exposure[0]));
        stops[cell.y*bins+cell.x]=log2(max(sceneLuminance,1e-5))+3;
    }
    GroupMemoryBarrierWithGroupSync();
    if(lane==0) {
        float total=0;
        [loop] for(uint n=0;n<bins*bins;++n)total+=stops[n];
        outputEV[tile]=total/(bins*bins);
    }
}
