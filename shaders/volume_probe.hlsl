// Sample the incident light entering the density integration. A column
// through the grid costs at most 128 depth steps. A series can compare
// the same volume before and after a camera move. Diagnostic only.
#include "sources.hlsli"
#include "view.hlsli"
struct Reprojection { float4 row[12]; };
[[vk::binding(0)]] ConstantBuffer<ClusterParameters> grid;
[[vk::binding(1),vk::image_format("r11g11b10f")]] RWTexture3D<float3> scattering;
[[vk::binding(2)]] Texture2D<float> endSlice;
[[vk::binding(3)]] StructuredBuffer<float> exposure;
[[vk::binding(4)]] RWStructuredBuffer<float4> data;
[[vk::binding(5)]] ConstantBuffer<Reprojection> repro;
[[vk::binding(6)]] ConstantBuffer<Viewport> viewport;
[[vk::binding(7)]] Texture2D<float> previousEnd;
[[vk::binding(8)]] StructuredBuffer<float> oldExposure;
[[vk::binding(9)]] Texture3D<float3> previous;
[[vk::binding(10)]] SamplerState linearClamp;
[[vk::binding(11)]] ConstantBuffer<Lighting> world;
#include "volume_history.hlsli"

static const uint lanes=64*36;
struct Destination { uint offset,rows,delta,frame; };
[[vk::push_constant]] ConstantBuffer<Destination> capture;

[numthreads(8,4,1)]
void main(uint2 t:SV_DispatchThreadID) {
    uint3 size;
    scattering.GetDimensions(size.x,size.y,size.z);
    float scale=1/max(1e-10,32*exposure[0]);
    if(capture.rows){
        // Full-grid cross sections. Composition advances to the centre
        // of each slice, starting at the first near plane. Convert
        // axial distance to distance along this column's camera ray.
        if(t.x>=size.x || t.y>=capture.rows)return;
        if(!any(t)){
            data[0]=asfloat(uint4(size,capture.rows));
            data[1]=float4(asfloat(capture.frame),exposure[0],grid.row[20].z,0);
        }
        uint2 xy=uint2(t.x,min(size.y-1,uint((t.y+0.5)*size.y/capture.rows)));
        uint end=min(size.z,uint(round(endSlice[xy]*255))+1);
        float2 uv=saturate((xy+0.5)*repro.row[8].xy);
        float2 screen=(uv-viewport.row[0].zw)/viewport.row[0].xy;
        float unit=length(cameraRay(screen,world.row[7].xyz,world.row[8].xyz,world.row[9].xyz));
        uint start=2+(t.x+size.x*t.y)*size.z;
        [loop] for(uint j=0;j<size.z;++j){
            float4 v=0;
            if(j<end)v=float4(scattering[uint3(xy,j)]*scale,(distanceAt(j+0.5)-distanceAt(0))*unit);
            data[start+j]=v;
        }
        return;
    }
    uint2 xy=min(size.xy-1,uint2((t+0.5)*size.xy/float2(64,36)));
    uint end=min(size.z,uint(round(endSlice[xy]*255))+1);
    float3 L=0,peak=0;
    float near=distanceAt(0);
    float boundary=near;
    float4 matched=0;
    [loop] for(uint j=0;j<end;++j){
        float3 v=scattering[uint3(xy,j)];
        float next=distanceAt(j+1);
        float ds=max(0,next-boundary);
        L+=v*ds;
        peak=max(peak,v);
        if(capture.delta && repro.row[9].w==0){
            float3 center=float3(xy,j)+0.5;
            float3 pos;
            float ratio;
            if(previousPosition(center,pos,ratio)){
                float3 old=previous.SampleLevel(linearClamp,previousSamplePoint(pos),0)*ratio;
                const float3 Y=float3(0.2126,0.7152,0.0722);
                matched+=float4(dot(v,Y),dot(old,Y),1,length(pos-center))*ds;
            }
        }
        boundary=next;
    }
    uint start=capture.offset;
    uint id=t.y*64+t.x;
    float lengthVisible=max(1e-10,boundary-near);
    data[start+id]=float4(L*(scale/lengthVisible),end);
    data[start+lanes+id]=float4(peak*scale,boundary);
    if(capture.delta){
        float weight=1/max(1e-10,matched.z);
        data[capture.delta+id]=matched*float4(scale*weight,scale*weight,1/lengthVisible,weight);
    }
}
