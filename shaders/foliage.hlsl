#include "texcoord.hlsli"
// Bake a view-independent silhouette from ordinary sampled images.
// The primary surface still uses the engine's full depth and material data.
[[vk::binding(0)]] Texture2D<float4> distortion;
[[vk::binding(1)]] Texture2D<float4> blades;
[[vk::binding(2)]] SamplerState linearRepeat;
[[vk::binding(3)]] RWStructuredBuffer<uint> atlas;
struct Foliage {
    float scale,displacement,erosion,opacity;
    float3 colour;
    uint kind;
    float4 tints[3];
    uint width;
};
[[vk::push_constant]] ConstantBuffer<Foliage> cfg;
[numthreads(8,8,1)]
void main(uint2 t:SV_DispatchThreadID) {
    float2 uv=(t+0.5)/cfg.width;
    float4 a=blades.SampleLevel(linearRepeat,uv,0);
    if(cfg.kind!=0){
        float alpha=a.a*cfg.opacity;
        float threshold=0.5;
        if(cfg.kind==2)alpha*=distortion.SampleLevel(linearRepeat,uv,0).a;
        if(cfg.kind==3)alpha=lerp(a.r,a.a,cfg.scale);
        // Keep a view-independent approximation to stochastic edge tests.
        // BG3's primary coverage still includes each view's angle and dither.
        if(cfg.kind==4){
            float top=clamp(cfg.scale+0.7,0,1);
            alpha=top>cfg.scale?smoothstep(cfg.scale,top,a.a):step(cfg.scale,a.a);
            alpha*=lerp(1,a.b,cfg.displacement);
            threshold=0.3333;
        }
        if(cfg.kind==5){
            float width=cfg.displacement-cfg.scale;
            float w=abs(width)<1e-6?step(cfg.scale,a.b):saturate((a.b-cfg.scale)/width);
            alpha*=w*w*(3-2*w);
        }
        if(cfg.kind==6){
            // Preserve the material layers. Camera cutaway distances and
            // their dither are only applicable to primary visibility.
            a=blades.SampleLevel(linearRepeat,uv*float2(cfg.scale,cfg.displacement),0);
            float2 control=distortion.SampleLevel(linearRepeat,uv,0).rg;
            float w=pow(max(abs(control.g+cfg.erosion),1e-4),cfg.colour.x);
            alpha=lerp(1,a.a,clamp(w,cfg.colour.y,cfg.colour.z))*(1-control.r);
        }
        // The two camera cutaway segments in the depth shader apply to
        // primary visibility. Keep the physical alpha cutoff for rays.
        if(cfg.kind==7)threshold=0.2;
        // A window can be opaque to the camera and transmit light. Its
        // shadow material discards samples strictly above half red.
        if(cfg.kind==9){
            if(a.r>0.5){
                atlas[t.y*cfg.width+t.x]=TRANSMITTING_TEXEL;
                return;
            }
            alpha=1;
            a.rgb=float3(0.33,0.30,0.27);
        }
        if(cfg.kind==10){
            a=blades.SampleLevel(linearRepeat,uv*cfg.scale,0);
            alpha=a.a;
        }
        if(cfg.kind==8){
            float3 dye=distortion.SampleLevel(linearRepeat,uv,0).rgb;
            float3 tint=dye.r*cfg.tints[0].rgb+dye.g*cfg.tints[1].rgb+dye.b*cfg.tints[2].rgb;
            a.rgb*=lerp(1,tint,saturate(dye.r+dye.g+dye.b));
            alpha=1;
        }
        uint3 c=uint3(saturate(a.rgb)*255+0.5);
        atlas[t.y*cfg.width+t.x]=c.x|(c.y<<8)|(c.z<<16)|((alpha>=threshold?254u:0u)<<24);
        return;
    }
    float shift=cfg.displacement*(2*distortion.SampleLevel(linearRepeat,uv*cfg.scale,0).x-1);
    float4 b=blades.SampleLevel(linearRepeat,uv+shift,0);
    float coverage=max(a.w,b.w)*(1-cfg.erosion*max(a.z,b.z))*cfg.opacity;
    uint3 c=uint3(saturate(cfg.colour.rgb)*255+0.5);
    uint alpha=coverage>=0.3333?254u:0u;
    atlas[t.y*cfg.width+t.x]=c.x|(c.y<<8)|(c.z<<16)|(alpha<<24);
}
