// Mode 0 probe only. Capture the signed world-space distance between
// the receiver and each solar cascade. No output is used by the renderer.
struct CascadeGrid { float4 row[20]; };
[[vk::binding(0)]] ConstantBuffer<CascadeGrid> grid;
[[vk::binding(1)]] Texture2DArray<float> maps;
[[vk::binding(2)]] RWStructuredBuffer<float4> data;
[numthreads(8,4,1)]
void main(uint2 t:SV_DispatchThreadID) {
    uint i=t.y*64+t.x;
    uint w,h,layers;
    maps.GetDimensions(w,h,layers);
    float3 pos=data[516+i*6].xyz;
    float4 depth=-65536;
    [unroll] for (uint j=0;j<4;++j) {
        uint r=4+j*4;
        float3 p=grid.row[r].xyz*pos.x+grid.row[r+1].xyz*pos.y+
                 grid.row[r+2].xyz*pos.z+grid.row[r+3].xyz;
        if(j>=layers || any(p<0) || any(p>=1)) continue;
        float shadow=maps.Load(int4(uint2(p.xy*uint2(w,h)),j,0));
        depth[j]=(shadow-p.z)*grid.row[2][j];
    }
    data[516+128+64*36*6+i]=depth;
    if(i==0) data[1]=float4(w,h,layers,1);
}
