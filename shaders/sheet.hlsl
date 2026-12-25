// Bake one animation cell. The camera material uses the colour texture.
// The depth-only material supplies the two coverage maps and a gradient
// that remaps erosion by particle age. Cache that gradient once per tile.
[[vk::binding(0)]] Texture2D<float4> colour;
[[vk::binding(1)]] Texture2D<float4> erosion;
[[vk::binding(2)]] Texture2D<float4> gradient;
[[vk::binding(3)]] Texture2D<float4> silhouette;
[[vk::binding(4)]] SamplerState linearClamp;
[[vk::binding(5)]] RWStructuredBuffer<uint> sheet;
[[vk::binding(6)]] RWStructuredBuffer<uint> thresholds;

struct Sheet {float2 start,span,scale;uint dissolve;};
[[vk::push_constant]] ConstantBuffer<Sheet> cell;

[numthreads(8,8,1)]
void main(uint2 px:SV_DispatchThreadID) {
    float2 uv=cell.start+((px+0.5)/256)*cell.span;
    uint3 c=uint3(saturate(colour.SampleLevel(linearClamp,uv,0).rgb)*255+0.5);
    // The single-cell variant uses a scaled erosion map, no independent
    // silhouette and a half-intensity threshold in the transfer gradient.
    float mask=cell.dissolve?1.0:silhouette.SampleLevel(linearClamp,uv,0).r;
    float t=erosion.SampleLevel(linearClamp,uv*cell.scale,0).r;
    uint column=mask<0.005?0:1+uint(saturate(t)*127+0.5);
    sheet[px.y*256+px.x]=c.x|(c.y<<8)|(c.z<<16)|(column<<24);
    if(all(px<128)){
        float a=gradient.SampleLevel(linearClamp,float2(px)/127,0).r;
        thresholds[px.y*128+px.x]=uint(a>=(cell.dissolve?0.5:0.005));
    }
}
