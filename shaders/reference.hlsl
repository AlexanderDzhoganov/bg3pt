// Opt-in baseline capture. Run only on a complete unmodified lighting
// pass (mode 0). This kernel writes the diagnostic readback buffer only.
#include "view.hlsli"
[[vk::binding(0)]] ConstantBuffer<Lighting> world;
[[vk::binding(1)]] ConstantBuffer<Camera> cam;
[[vk::binding(2)]] StructuredBuffer<float> exposure;
[[vk::binding(3)]] Texture2D<float2> normals;
[[vk::binding(4)]] Texture2D<float4> base;
[[vk::binding(5)]] Texture2D<float4> material;
[[vk::binding(6)]] Texture2D<float> depth;
[[vk::binding(7)]] Texture2D<float> sunMask;
[[vk::binding(8),vk::image_format("r11g11b10f")]] RWTexture2D<float3> diffuse;
[[vk::binding(9),vk::image_format("r11g11b10f")]] RWTexture2D<float3> specular;
[[vk::binding(10)]] RWStructuredBuffer<float4> data;
[numthreads(8,4,1)]
void main(uint2 t:SV_DispatchThreadID) {
    uint i=t.y*64+t.x;
    uint2 size;
    depth.GetDimensions(size.x,size.y);
    if(i==0){
        data[0]=float4(world.row[1].rgb,exposure[0]);
        data[1]=0;
        data[2]=float4(world.row[0].xyz,0);
        data[3]=float4(0,size,0);
    }
    uint2 pixel=min(size-1,uint2((t+0.5)*size/float2(64,36)));
    float2 uv=(pixel+0.5)/float2(size);
    float3 pos=cameraRay(uv,world.row[7].xyz,world.row[8].xyz,world.row[9].xyz)*depth[pixel];
    float3 n=inWorld(decodeNormal(normals[pixel]),world.row[3].xyz,world.row[4].xyz,world.row[5].xyz);
    float4 m=material[pixel];
    uint tags=uint(round(saturate(m.w)*255));
    uint o=516+i*6;
    data[o]=float4(pos,tags&7);
    data[o+1]=float4(n,(tags>>4)&7);
    data[o+2]=float4(base[pixel].rgb,m.x);
    data[o+3]=float4(diffuse[pixel],0);
    data[o+4]=float4(specular[pixel],0);
    uint2 maskSize;
    sunMask.GetDimensions(maskSize.x,maskSize.y);
    float visibility=-1;
    if(all(maskSize==size))visibility=sunMask[pixel];
    data[o+5]=float4(visibility,dot(n,world.row[0].xyz),cam.row[12].y*depth[pixel],0);
    float2 peak=0;
    uint invalid=0,count=0;
    for(uint y=t.y;y<size.y;y+=36)
        for(uint x=t.x;x<size.x;x+=64){
            float3 a=diffuse[uint2(x,y)],b=specular[uint2(x,y)];
            if(!all(isfinite(a)) || !all(isfinite(b)))++invalid;
            peak=max(peak,float2(max(a.x,max(a.y,a.z)),max(b.x,max(b.y,b.z))));
            ++count;
        }
    data[516+128+64*36*7+i]=float4(peak,invalid,count);
}
