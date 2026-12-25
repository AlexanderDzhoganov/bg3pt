// The first hit comes from BG3's G-buffer. This is a separate, coarse
// albedo bake for GI rays that leave that view. No lighting is copied.
[[vk::binding(0)]] ByteAddressBuffer layers;
#if GROUND_ARRAY
[[vk::binding(1)]] Texture2DArray<float4> paint;
#else
[[vk::binding(1)]] Texture2D<float4> paint;
#endif
[[vk::binding(2)]] Texture2D<float4> primaryIDs;
[[vk::binding(3)]] Texture2D<float4> extraIDs;
[[vk::binding(4)]] SamplerState edge;
[[vk::binding(5)]] SamplerState repeatUV;
[[vk::binding(6)]] RWStructuredBuffer<uint> cache;
[[vk::binding(7)]] StructuredBuffer<uint> ready;
[[vk::binding(32,1)]] Texture2D<float4> diffuseMaps[];
struct Params {
    float2 scale,origin;
    float4 windows[2];
    uint count,width,baseLayer;
    float transition;
};
[[vk::push_constant]] ConstantBuffer<Params> p;
#if GROUND_ARRAY
uint4 palette(float2 coord,uint halfSet){
    float4 rect=p.windows[halfSet];
    int2 at=int2(2*coord+rect.xy);
    if(any(at<0)||any(at>=rect.zw))return 255u;
    uint2 xy=uint2(at);
    float4 rgba=halfSet?extraIDs[xy]:primaryIDs[xy];
    return uint4(round(rgba*255));
}
#endif

// BG3 supplies a base layer even where the paint mask is empty. The
// painted material can suppress its own weight with its height channel.
// Retain at most the four strongest painted layers and blend the residual
// against the base. This cache still uses planar projection and a coarse mip.
bool sampleLayer(uint layer,float2 coord,out float4 c){
    c=0;
    if(layer>=64)return false;
    uint address=112*layer;
    float surface=asfloat(layers.Load(address));
    if(surface==-1){
        c.a=.5;
        return true;
    }
    if(!(surface>=0 && surface<p.count))return false;
    uint id=uint(surface);
    if(!(ready[id>>5]&(1u<<(id&31))))return false;
    float frequency=clamp(asfloat(layers.Load(address+64)),0.01,1024);
    uint w,h;
    diffuseMaps[NonUniformResourceIndex(id)].GetDimensions(w,h);
    float mip=log2(max(1.0,frequency*max(w,h)*64.0/p.width));
    c=diffuseMaps[NonUniformResourceIndex(id)].SampleLevel(repeatUV,coord*float2(frequency,-frequency),mip);
    return all(isfinite(c));
}
struct Paint {
    float4 priority;
    float4 colors[4];
    float4 available;
};
void splat(uint layer,float coverage,float2 coord,inout Paint result){
    if(!(coverage>.001))return;
    float4 c;
    if(!sampleLayer(layer,coord,c))return;
    float4 color=float4(c.rgb,1)*coverage;
    result.available+=color;
    float4 control=asfloat(layers.Load4(112*layer+48));
    if(c.a+coverage<=1+control.w)return;
    float importance=coverage*pow(max(abs(c.a),1e-4),clamp(control.z,0,32))*control.x;
    if(!(importance>.01))return;
    importance+=control.y;
    if(!(importance>.01))return;
    [unroll]for(uint k=0;k<4;k++){
        if(importance>result.priority[k]){
            float old=result.priority[k];
            result.priority[k]=importance;
            importance=old;
            float4 prior=result.colors[k];
            result.colors[k]=color;
            color=prior;
        }
    }
}
float4 blendLayers(float2 coord,Paint state){
    float residual=saturate(1-dot(state.priority,1.0.xxxx));
    float peak=max(residual,state.priority.x);
    float4 result=0;
    [unroll]for(uint k=0;k<4;k++)
        result+=state.colors[k]*(max(0,state.priority[k]-peak+p.transition)+1e-6);
    if(residual>0){
        float4 c;
        if(sampleLayer(p.baseLayer,coord,c))
            result+=float4(c.rgb,1)*(residual*p.transition);
    }
    return result.w>0 && all(isfinite(result))?result:state.available;
}
[numthreads(8,8,1)]
void main(uint2 at:SV_DispatchThreadID){
    float2 coord=p.origin+(at+0.5)*(64.0/p.width);
    float2 uv=coord*p.scale;
    Paint state=(Paint)0;
#if GROUND_ARRAY
    uint w,h,slices;
    paint.GetDimensions(w,h,slices);
    [loop]for(uint halfSet=0;halfSet<2;halfSet++){
        uint4 ids=palette(coord,halfSet);
        [loop]for(uint k=0;k<4;k++){
            uint layer=ids[k];
            if(layer>=min(64u,slices*4))continue;
            float coverage=paint.SampleLevel(edge,float3(uv,layer>>2),0)[layer&3];
            splat(layer,coverage,coord,state);
        }
    }
#else
    float4 weight=paint.SampleLevel(edge,uv,0);
    [loop]for(uint k=0;k<4;k++)splat(k,weight[k],coord,state);
#endif
    float4 result=blendLayers(coord,state);
    uint packed=0xffffffffu;
    if(result.w>0 && all(isfinite(result))){
        uint3 c=uint3(saturate(result.rgb/result.w)*255+0.5);
        packed=0xfe000000u|c.x|(c.y<<8)|(c.z<<16);
    }
    cache[at.y*p.width+at.x]=packed;
}
