// Fill native VkAccelerationStructureInstanceKHR rows directly on the GPU.
// Camera markers claim their transform first. Duplicate cascades and invalid
// transforms use an identity transform with a zero visibility mask.
#include "instance_offset.hlsli"
struct Job {uint4 index;float4 bias;};
struct Params {uint first,count,mask,reserved;};
[[vk::push_constant]] ConstantBuffer<Params> params;
[[vk::binding(0)]] ByteAddressBuffer inputs;
[[vk::binding(1)]] StructuredBuffer<Job> tasks;
[[vk::binding(2)]] RWStructuredBuffer<uint> owners;
[[vk::binding(3)]] RWByteAddressBuffer instances;
[[vk::binding(4)]] StructuredBuffer<float4> vertices;

bool valid(float4 a,float4 b,float4 c){
    return all(abs(a)<=1e6)&&all(abs(b)<=1e6)&&all(abs(c)<=1e6)&&abs(dot(a.xyz,cross(b.xyz,c.xyz)))>1e-14;
}
// A saturated bend changes direction around the instance origin while
// preserving the length of the scaled corner. Translation stays separate.
float3 shift(float3 p,float4 a,float4 b,float4 c){
    float3 r=float3(dot(a.xyz,p),dot(b.xyz,p),dot(c.xyz,p));
    float3 q=r+1;
    return q*sqrt(dot(r,r)/max(dot(q,q),1e-14))-r;
}
void bend(uint dst,inout float4 a,inout float4 b,inout float4 c){
    uint base=triangleBase(instances.Load(dst+48)&0xffffffu)*3;
    float3 p=vertices[base].xyz,s=vertices[base+1].xyz,t=vertices[base+2].xyz;
    float3 u=s-p,v=t-p,n=cross(u,v);
    float det=dot(n,n);
    if(!(det>1e-14))return;
    // Fit the three corner displacements as a linear function of the
    // original triangle's barycentrics. The normal derivative is zero.
    float3 x=cross(v,n)/det,y=cross(n,u)/det;
    float4 U=float4(x,-dot(p,x)),V=float4(y,-dot(p,y));
    float3 d=shift(p,a,b,c),du=shift(s,a,b,c)-d,dv=shift(t,a,b,c)-d;
    float4 A=a+du.x*U+dv.x*V,B=b+du.y*U+dv.y*V,C=c+du.z*U+dv.z*V;
    A.w+=d.x;B.w+=d.y;C.w+=d.z;
    if(valid(A,B,C)){a=A;b=B;c=C;}
}

uint mixRow(uint h,float4 v) {
    uint4 q=asuint(int4(round(v*float4(512,512,512,64))));
    // Keep quantization and update order identical to hostKey in mesh.cpp.
    [unroll] for(uint j=0;j<4;++j)h=(h^q[j])*16777619u;
    return h;
}
bool claim(uint key) {
    key^=key>>16;
    key*=0x7feb352du;
    key^=key>>15;
    if(key==0xffffffffu)--key;
    [loop] for(uint j=0;j<12;++j) {
        uint previous;
        InterlockedCompareExchange(owners[(key+j)&params.mask],0xffffffffu,key,previous);
        if(previous==key)return false;
        if(previous==0xffffffffu)return true;
    }
    // A full probe sequence can cost an extra intersection. It should
    // never make a valid object disappear from the scene.
    return true;
}
[numthreads(64,1,1)]
void main(uint i:SV_DispatchThreadID) {
    if(i>=params.count)return;
    Job job=tasks[params.first+i];
    uint src=job.index.x;
    uint dst=64*job.index.y;
    float4 a,b,c;
    if(src==0xffffffffu){
        // The host provided a key and already filled any destination.
        bool keep=claim(job.index.z);
        if(job.index.y==0xffffffffu)return;
        if(!keep)instances.Store(dst+48,0);
        if(!keep || !job.index.w)return;
        a=asfloat(instances.Load4(dst));
        b=asfloat(instances.Load4(dst+16));
        c=asfloat(instances.Load4(dst+32));
    }else{
        a=asfloat(inputs.Load4(src));
        b=asfloat(inputs.Load4(src+16));
        c=asfloat(inputs.Load4(src+32));
        a.w+=job.bias.x;b.w+=job.bias.y;c.w+=job.bias.z;
        bool ok=valid(a,b,c);
        if(ok)ok=claim(mixRow(mixRow(mixRow(job.index.z,a),b),c));
        if(job.index.y==0xffffffffu)return;
        if(!ok){
            a=float4(1,0,0,0);b=float4(0,1,0,0);c=float4(0,0,1,0);
            instances.Store(dst+48,0);
            job.index.w=0;
        }
    }
    if(job.index.w)bend(dst,a,b,c);
    instances.Store4(dst,asuint(a));
    instances.Store4(dst+16,asuint(b));
    instances.Store4(dst+32,asuint(c));
}
