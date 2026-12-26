// Read the game's scattering and extinction coefficients while the
// density output is still bound in GENERAL. Nothing here samples light.
[[vk::binding(0)]] Texture3D<float4> medium;
[[vk::binding(1)]] Texture2D<float> endSlice;
[[vk::binding(2),vk::image_format("rgba16f")]] RWTexture3D<float4> coarse;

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
        uint2 xy=min(id.xy*4+uint2(i&1,i>>1)*2+1,src.xy-1);
        uint last=min(uint(round(endSlice[xy]*255)),src.z-1);
        if(z<=last){
            float4 sample=medium[uint3(xy,min(last,z+(i&1)))];
            if(all(isfinite(sample))){
                sum+=max(sample,0);
                count++;
            }
        }
    }
    coarse[id]=sum/(8192*max(count,1));
}
