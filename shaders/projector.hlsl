// Resample authored colour masks once per texture assignment. A sRGB view
// linearizes on sample. Square-root encoding preserves dim coloured shafts.
[[vk::binding(0)]] Texture2D<float4> mask;
[[vk::binding(1)]] SamplerState linearClamp;
[[vk::binding(2)]] RWStructuredBuffer<uint> tile;
uint packColour(float3 v){
    uint3 code=uint3(sqrt(saturate(v))*1023+0.5);
    return code.r|(code.g<<10)|(code.b<<20);
}
[numthreads(8,8,1)]
void main(uint2 px : SV_DispatchThreadID) {
    uint w,h;
    mask.GetDimensions(w,h);
    float lod=log2(max(w,h)/256.0);
    tile[px.x+px.y*256]=packColour(mask.SampleLevel(linearClamp,(px+0.5)/256.0,max(lod,0)).rgb);
    if(all(px<64)) {
        float3 v=mask.SampleLevel(linearClamp,(px+0.5)/64.0,max(lod+2,4.0)).rgb;
        tile[65536+px.x+px.y*64]=packColour(v);
    }
}
