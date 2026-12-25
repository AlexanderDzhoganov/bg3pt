// Masked blocker cards are only visible to the directional light.
// Pack a 1024-square coverage field into one regular large atlas slot.
[[vk::binding(0)]] Texture2D<float4> mask;
[[vk::binding(1)]] SamplerState linearClamp;
[[vk::binding(2)]] RWStructuredBuffer<uint> bits;
[numthreads(8,8,1)]
void main(uint2 t:SV_DispatchThreadID) {
    uint packed=0;
    [unroll]for(uint j=0;j<32;j++) {
        float2 uv=(float2(t.x*32+j,t.y)+0.5)/1024;
        if(mask.SampleLevel(linearClamp,uv,0).a>=0.2)packed|=1u<<j;
    }
    bits[t.y*32+t.x]=packed;
}
