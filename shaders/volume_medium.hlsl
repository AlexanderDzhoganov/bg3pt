// Read the game's scattering and extinction coefficients while the
// density output is still bound in GENERAL. Nothing here samples light.
[[vk::binding(0)]] Texture3D<float4> medium;
[[vk::binding(1)]] Texture2D<float> endSlice;
[[vk::binding(2),vk::image_format("rgba16f")]] RWTexture3D<float4> coarse;
[[vk::binding(3)]] SamplerState linearClamp;

[numthreads(8,8,1)]
void main(uint3 id:SV_DispatchThreadID) {
    uint3 size,src;
    coarse.GetDimensions(size.x,size.y,size.z);
    if(any(id>=size))return;
    medium.GetDimensions(src.x,src.y,src.z);
    // Take one sample in each quadrant of a 4x4x2 brick. Don't read
    // unpopulated slices past the end of any column at a depth edge.
    float4 sum=0;
    float count=0;
    uint z=2*id.z;
    [unroll]for(uint i=0;i<4;i++){
        uint2 first=id.xy*4+uint2(i&1,i>>1)*2;
        // A foreground edge may cover all four usual taps while leaving
        // a narrow opening. Look for an open neighbour in each quadrant
        // before treating the whole brick as clear air. Gather at the
        // centre of the four texels and reorder into row-major order.
        uint4 ends=uint4(round(endSlice.GatherRed(linearClamp,(first+1.0)/src.xy).wzxy*255));
        uint k=z<=ends.w?3:z<=ends.z?2:z<=ends.y?1:0;
        uint last=min(ends[k],src.z-1);
        if(z<=last){
            uint2 xy=min(first+uint2(k&1,k>>1),src.xy-1);
            float4 sample=medium[uint3(xy,min(last,z+(i&1)))];
            if(all(isfinite(sample))){
                sum+=max(sample,0);
                count++;
            }
        }
    }
    coarse[id]=sum/(8192*max(count,1));
}
