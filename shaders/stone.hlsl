// Bake the diffuse part of a layered surface only. A ray that reaches
// the visible surface still uses the full G-buffer material. Outside
// that view a fixed UV footprint approximates the world-space detail.
[[vk::binding(0)]] Texture2D<float4> bed;
[[vk::binding(1)]] Texture2D<float4> vein;
[[vk::binding(2)]] Texture2D<float4> deposit;
[[vk::binding(3)]] Texture2D<float4> weights;
[[vk::binding(4)]] Texture2D<float4> noise;
[[vk::binding(5)]] SamplerState wrapLinear;
[[vk::binding(6)]] RWStructuredBuffer<uint> cache;
struct Params {
    float3 tint;
    float primary;
    float secondary,detail,blendBias,blendPower;
    float bedBias,bedPower,minimum,maximum;
    uint kind,width;
};
[[vk::push_constant]] ConstantBuffer<Params> p;

float3 colour(Texture2D<float4> image,float2 uv,float scale) {
    uint w,h;
    image.GetDimensions(w,h);
    float footprint=max(w,h)*abs(scale)/p.width;
    return image.SampleLevel(wrapLinear,uv*scale,log2(max(1,footprint))).rgb;
}
float maskWeight(float a,float exponent) {
    return saturate(pow(max(abs(a),0.0001),clamp(exponent,0.01,32)));
}

[numthreads(8,8,1)]
void main(uint2 t:SV_DispatchThreadID) {
    if(p.kind>=3){
        // Fit two through five independent maps into one 256x256 page.
        uint2 size=uint2(p.kind==5?85:128,p.kind==6?256:128);
        uint patch=t.x/size.x+(t.y/size.y)*(p.kind==5?3:2);
        float2 coord=((t%size)+0.5)/size;
        float4 texel=0;
        if(patch==0)texel=bed.SampleLevel(wrapLinear,coord*p.primary,0);
        else if(patch==1)texel=vein.SampleLevel(wrapLinear,coord*p.secondary,0);
        else if(patch==2)texel=deposit.SampleLevel(wrapLinear,coord*p.detail,0);
        else if(patch==3)texel=weights.SampleLevel(wrapLinear,coord*p.blendBias,0);
        else if(patch==4)texel=noise.SampleLevel(wrapLinear,coord*p.blendPower,0);
        uint4 rgba=uint4(saturate(texel)*255+0.5);
        cache[t.y*p.width+t.x]=rgba.r|(rgba.g<<8)|(rgba.b<<16)|(rgba.a<<24);
        return;
    }
    float2 uv=(t+0.5)/p.width;
    float3 w=colour(weights,uv,1);
    float3 first=colour(bed,uv,p.primary);
    float3 c;
    if(p.kind==1){
        float3 grain=colour(noise,uv,1);
        float a=maskWeight(w.b+grain.b+p.blendBias,p.blendPower);
        float b=maskWeight(grain.g-w.g+p.bedBias,p.bedPower);
        float3 second=colour(vein,uv,p.secondary);
        float3 last=colour(deposit,uv,p.detail);
        c=lerp(first,lerp(second,last,a),saturate(clamp(b,p.minimum,p.maximum)));
    }else{
        float3 second=colour(vein,uv,p.primary);
        float3 top=colour(deposit,uv,p.secondary);
        float3 rock=lerp(lerp(first,second,w.g),p.tint,w.r);
        // The slope is unavailable in the material atlas. Integrate the
        // upward blend over a hemisphere for this Lambertian approximation.
        c=lerp(rock,top,0.5);
    }
    uint3 rgb=uint3(saturate(c)*255+0.5);
    cache[t.y*p.width+t.x]=0xfe000000u|rgb.r|(rgb.g<<8)|(rgb.b<<16);
}
