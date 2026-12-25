struct Vertex {
    float4 position:SV_Position;
    [[vk::location(0)]] float3 ray:TEXCOORD0;
};
Vertex main(uint i:SV_VertexID){
    Vertex v;
    v.position=float4(i==1?3:-1,i==2?3:-1,0,1);
    v.ray=float3(0,0.8,0.6);
    return v;
}
