// Fill native VkAccelerationStructureInstanceKHR rows directly on the GPU.
// Camera markers claim their transform first. Duplicate cascades and invalid
// transforms use an identity transform with a zero visibility mask.
struct Job {uint4 index;float4 bias;};
struct Params {uint first,count,mask,reserved;};
[[vk::push_constant]] ConstantBuffer<Params> params;
[[vk::binding(0)]] ByteAddressBuffer inputs;
[[vk::binding(1)]] StructuredBuffer<Job> tasks;
[[vk::binding(2)]] RWStructuredBuffer<uint> owners;
[[vk::binding(3)]] RWByteAddressBuffer instances;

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
    if(src==0xffffffffu){
        // The host provided a key and already filled any destination.
        bool keep=claim(job.index.z);
        if(!keep && job.index.y!=0xffffffffu)instances.Store(64*job.index.y+48,0);
        return;
    }
    float4 a=asfloat(inputs.Load4(src));
    float4 b=asfloat(inputs.Load4(src+16));
    float4 c=asfloat(inputs.Load4(src+32));
    a.w+=job.bias.x;b.w+=job.bias.y;c.w+=job.bias.z;
    bool ok=all(abs(a)<=1e6)&&all(abs(b)<=1e6)&&all(abs(c)<=1e6)&&abs(dot(a.xyz,cross(b.xyz,c.xyz)))>1e-14;
    if(ok)ok=claim(mixRow(mixRow(mixRow(job.index.z,a),b),c));
    if(job.index.y==0xffffffffu)return;
    uint dst=64*job.index.y;
    if(!ok){
        a=float4(1,0,0,0);b=float4(0,1,0,0);c=float4(0,0,1,0);
        instances.Store(dst+48,0);
    }
    instances.Store4(dst,asuint(a));
    instances.Store4(dst+16,asuint(b));
    instances.Store4(dst+32,asuint(c));
}
