// Opt-in diagnostics. Full-grid extrema, sparse path data and the active
// lights. Only dispatched on manual capture.
#define BG3PT_FIBER 24
#define BG3PT_ATLAS 18
#include "gi.hlsli"
#include "direction.hlsli"
[[vk::binding(16)]] StructuredBuffer<uint4> screenDI;
[[vk::binding(17)]] StructuredBuffer<PackedGI> screenGI;
[[vk::binding(19),vk::image_format("r11g11b10f")]] RWTexture2D<float3> diffuse;
[[vk::binding(20),vk::image_format("r11g11b10f")]] RWTexture2D<float3> specular;
[[vk::binding(21)]] RWStructuredBuffer<float4> data;
[[vk::binding(22)]] StructuredBuffer<uint2> work;
[[vk::binding(23)]] ByteAddressBuffer instances;
// Measure how much of a blocked light could pass through nearby cards
// without skipping solid geometry. One traversal covers all three ranges.
float4 cardRecovery(Surface s, Incident e) {
    RayDesc ray;
    float offset=offsetFor(s.p);
    ray.Origin=pathOrigin(s,e.l);
    ray.Direction=e.l;
    ray.TMin=offset*.5;
    ray.TMax=max(offset,e.distance-2*offset);
    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(scene,RAY_FLAG_NONE,params.mode==11?3:7,ray);
    float farthest=0;
    while(q.Proceed()){
        if(q.CandidateType()!=CANDIDATE_NON_OPAQUE_TRIANGLE)continue;
        float d=q.CandidateTriangleRayT();
        if(d<=farthest)continue;
        uint tri=triangleBase(q.CandidateInstanceID())+q.CandidatePrimitiveIndex()
                 +q.CandidateGeometryIndex()*params.alphaBase;
        if(covered(ray.Origin+d*ray.Direction,params.size,tri,q.CandidateTriangleBarycentrics()))
            farthest=d;
    }
    if(q.CommittedStatus()!=COMMITTED_NOTHING)return 0;
    return float4(farthest<.02,farthest<.08,farthest<.25,1);
}
[numthreads(8,4,1)]
void main(uint2 t:SV_DispatchThreadID) {
    uint i=t.y*64+t.x;
    const uint extra=516+64*36*6;
    Cell global=globalCell((Cell)0);
    if(i==0){
        data[0]=float4(solarPower(0),exposure[0]);
        // Keep clear-sky power, cloud transmittance and the authored
        // controls separate. This appendix is only written during probes.
        const uint solar=516+128+1+25*64*36;
        data[solar]=float4(clearSolarPower(),(params.flags&8)!=0?cloudShadow(0):1);
        data[solar+1]=world.row[0];
        data[solar+2]=world.row[1];
        data[solar+3]=world.row[13];
        data[solar+4]=world.row[15];
        data[solar+5]=world.row[23];
        data[solar+6]=world.row[24];
        data[solar+7]=world.row[10];
        data[solar+8]=world.row[12];
        data[solar+9]=world.row[14];
        data[solar+10]=world.row[16];
        data[solar+11]=float4(world.row[18].xyz,(params.flags&8)!=0?cloudShadow(0,RAW_CLOUD_SHADOW):1);
        data[1]=float4(global.points,global.spots,global.count,params.frame);
        data[2]=float4(skyRadiance(float3(0,1,0)),params.history);
        data[3]=float4(params.mode,params.size,params.flags&255);
        // Read the same range markers that were uploaded with this TLAS.
        // GPU deduplication clears the mask but preserves the offset.
        uint size;
        instances.GetDimensions(size);
        uint count=clamp(instances.Load(52)&0xffffff,1u,size/64u);
        uint tail=instances.Load((count-1)*64+52)&0xffffff;
        uint firstHidden=tail>0?min(tail,count):count;
        uint live=0,panels=0;
        [loop] for(uint j=firstHidden;j<count;++j) {
            uint mask=instances.Load(j*64+48)>>24;
            live+=uint(mask!=0);
            panels+=uint((mask&8)!=0);
        }
        data[extra+128+2*64*36]=float4(firstHidden,count-firstHidden,live,panels);
    }
    if(i<min(128u,global.count)){
        uint key=keyAt(global,i);
        uint index=key&65535;
        uint a=4+i*4;
        if(key>=PROJECTOR && index<params.projectorCount){
            Projector p=projectors[index];
            data[a]=float4(p.radiance*((p.flags&1)?exposure[0]:1.0),key);
            data[a+1]=float4(p.direction,p.medium);
            data[a+2]=float4(p.extent,p.flags);
            data[a+3]=float4(p.edge,p.shadowWeight,p.channels&255);
            data[extra+i]=float4(p.shadowFlags&3,p.shadowWeight,1,0);
        }else if(index<params.lightCount){
            Light l=lights[index];
            data[a]=float4(l.radiance.xyz*(l.exposure<0?exposure[0]:1.0),key);
            data[a+1]=float4(l.position.xyz,l.exposure);
            data[a+2]=float4(l.falloff,l.bias,l.position.w,l.mask&255);
            data[a+3]=l.axis;
            data[extra+i]=float4(l.shadowFlags&3,l.shadowWeight,l.bias<0?1:0,0);
        }
    }
    // The light metadata's fourth component is reserved. Partition
    // the queue over the same writers, avoiding additional runtime
    // atomics and preserving the layout of older diagnostic captures.
    if(i<126){
        uint glossy=0;
        [loop]for(uint j=i;j<work[1].y;j+=126)glossy+=work[4+j].x>>31;
        data[extra+i].w=glossy;
    }
    if(i==126)data[extra+i].w=-1;
    if(i==127)data[extra+i].w=work[1].y;
    uint2 pixel=min(params.size-1,uint2((t+0.5)*params.size/float2(64,36)));
    Surface s=surfaceAt(pixel);
    uint o=516+i*6;
    data[o]=float4(s.p,s.kind);
    data[o+1]=float4(s.n,s.channel);
    data[o+2]=float4(s.diffuse,s.rough);
    data[o+3]=float4(diffuse[pixel],screenDI[pixel.y*params.size.x+pixel.x].x&DI_KEY_MASK);
    PackedGI b=(PackedGI)0;
    if(params.mode!=6)b=screenGI[tileIndex(tileOf(pixel))];
    data[o+4]=float4(specular[pixel],float(historyAge(b)));
    float4 blocker=0,faces=0;
    if(!sky(s)){
        RayDesc shadow;
        float eps=offsetFor(s.p);
        shadow.Origin=s.p+s.n*eps;
        shadow.Direction=world.row[0].xyz;
        shadow.TMin=eps*0.5;
        shadow.TMax=700;
        RayQuery<RAY_FLAG_NONE> q;
        q.TraceRayInline(scene,RAY_FLAG_NONE,255,shadow);
        CHECK_CUTOUT(q,shadow,params.size)
        if(q.CommittedStatus()==COMMITTED_TRIANGLE_HIT){
            uint index=q.CommittedInstanceIndex();
            uint base=triangleBase(q.CommittedInstanceID())+q.CommittedGeometryIndex()*params.alphaBase;
            uint primitive=q.CommittedPrimitiveIndex();
            // Map the auxiliary feedback instances into their parent stream.
            if(feedbackInstance(q.CommittedInstanceID())){
                uint start=base>=params.alphaBase?params.alphaBase:0;
                primitive+=base-start;
                base=start;
            }
            blocker=float4(index,base,primitive,q.CommittedRayT());
            faces.x=q.CommittedTriangleFrontFace()?1:-1;
        }
    }
    data[o+5]=blocker;

    // Draw an independent first-bounce ray from the GI proposal. Report
    // hit classification and throughput, without changing any reservoirs.
    float4 sampleInfo=0,owner=0;
    if(!sky(s) && s.kind!=1){
        uint rng=hash32(i+0x5782u);
        float pdf;
        float3 l=sampleDirection(s,pdf,rng);
        if(pdf>1e-9){
            float3 origin=pathOrigin(s,l);
            Hit hit=intersect(origin,l,350,RAY_FLAG_CULL_BACK_FACING_TRIANGLES);
            sampleInfo=float4(1,luminance(total(bsdf(s,l)))/pdf,0,0);
            if(hit.index!=INVALID){
                float3 p=origin+l*hit.distance;
                bool onscreen;
                uint2 at;
                if(visibleEndpoint(p,viewDepth(p),at,onscreen))sampleInfo.x=2;
                else if(asuint(vertices[hit.index*3].w)==BLACK_BLOCKER)sampleInfo.x=5;
                else if(coverageHeader(asuint(vertices[hit.index*3].w)))sampleInfo.x=6;
                else sampleInfo.x=texelAt(hit.index,hit.bary)!=0xffffffffu?3:4;
                sampleInfo.z=hit.distance;
                faces.y=hit.front?1:-1;
                uint header=asuint(vertices[hit.index*3].w);
                uint flags=uint(header==1 || terrainHeaderValid(header));
                flags|=uint(!hit.feedback && (instances.Load(hit.instance*64+52)&0xffffff)!=0)<<1;
                flags|=uint((header>>20)!=0)<<2;
                // The auxiliary streams share the main unpack order, including
                // any holes left by culled objects. A local primitive number
                // alone would identify the wrong draw when visibility changes.
                if(hit.feedback){
                    flags|=8;
                    uint cutout=uint(hit.index>=params.alphaBase);
                    owner=float4(1+cutout,hit.index-cutout*params.alphaBase,hit.instance,header>>20);
                }
                sampleInfo.w=flags+((1+(hit.offset>>6))<<4);
            }
        }
    }
    data[extra+128+2*64*36+1+i]=sampleInfo;
    data[extra+128+4*64*36+1+i]=owner;

    // Compare the terrain cache and the real G-buffer at the same
    // surface. A ray that strikes a different object is not a match.
    float4 comparison=float4(-1,-1,-1,-1);
    if(!sky(s) && s.kind!=1){
        float dist=length(s.p);
        float epsilon=max(.01,.001*dist);
        Hit h=intersect(0,safeNormal(s.p),dist+epsilon);
        // A prop may be cut away for the camera but present in the
        // shadow draw. Report its ID and how far in front of the visible
        // surface it lies. Distances are along the camera ray, in metres.
        if(h.index!=INVALID && h.distance<dist-epsilon)faces.zw=float2(h.instance+1,dist-h.distance);
        if(h.index!=INVALID && abs(h.distance-dist)<=epsilon){
            uint header=asuint(vertices[h.index*3].w);
            if(header==1 || terrainHeaderValid(header)){
                uint value=texelAt(h.index,h.bary);
                if(value!=0xffffffffu)comparison.rgb=texelColor(value);
                comparison.w=luminance(s.diffuse);
            }
        }
    }
    data[extra+128+3*64*36+1+i]=comparison;
    // Enumerate the cell to distinguish missing energy due to occlusion
    // from a mismatch in proposal weights. Never run on a measured frame.
    float4 reference=0;
    float4 blockedLamp=0,recovered=0,cards=0;
    float4 cellInfo=float4(-1,0,0,0);
    if(!sky(s) && s.kind!=1) {
        Cell c=cellAt(pixel,s.depth);
        uint4 di=screenDI[pixel.y*params.size.x+pixel.x];
        cellInfo=float4(c.count,0,di.x>>24,asfloat(di.y));
        [loop] for(uint j=0;j<min(128u,c.count);++j) {
            uint key=keyAt(c,j);
            Incident e=incidentAt(s,key);
            float f=target(s,e);
            if(f<=0)continue;
            cellInfo.y+=1;
            float ray=localVisibility(s,e.l,e.distance,e.fixture);
            reference+=f*float4(1,ray,lerp(1,ray,e.shadowWeight),e.shadowWeight==0?1:0);
            // Capture only. Separate close self-shadowing from an emitter
            // inside an opaque fixture without changing live visibility.
            float lost=(1-ray)*f*e.shadowWeight;
            if(lost>0) {
                cards+=lost*cardRecovery(s,e);
                if(lost>blockedLamp.y) {
                    Hit h=intersect(pathOrigin(s,e.l),e.l,e.distance);
                    blockedLamp=float4(key,lost,h.distance,dot(s.n,e.l));
                }
                [unroll]for(uint k=0;k<4;++k) {
                    float d=k==0?.02:k==1?.08:.25;
                    Surface shifted=s;
                    if(k<3)shifted.p+=e.l*d;
                    if(e.distance<=d || unblocked(shifted,e.l,e.distance-d,false,e.fixture))recovered[k]+=lost;
                }
            }
        }
    }
    data[extra+128+i]=reference;
    const uint blockers=516+128+1+25*64*36+12;
    data[blockers+i]=blockedLamp;
    data[blockers+64*36+i]=recovered;
    data[blockers+2*64*36+i]=cards;
    data[blockers+3*64*36+i]=faces;
    data[extra+128+5*64*36+1+i]=cellInfo;
    // Cover every pixel of both linear HDR targets. Interleave the work so
    // adjacent lanes always read adjacent pixels, including at odd extents.
    float2 peak=0;
    uint4 location=t.xyxy;
    uint invalid=0,count=0;
    [loop] for(uint y=t.y;y<params.size.y;y+=36)
        [loop] for(uint x=t.x;x<params.size.x;x+=64){
            float3 a=diffuse[uint2(x,y)],b=specular[uint2(x,y)];
            if(!all(isfinite(a)) || !all(isfinite(b)))++invalid;
            float2 value=float2(max(a.x,max(a.y,a.z)),max(b.x,max(b.y,b.z)));
            if(value.x>peak.x)location.xy=uint2(x,y);
            if(value.y>peak.y)location.zw=uint2(x,y);
            peak=max(peak,value);
            ++count;
        }
    data[extra+128+64*36+i]=float4(peak,invalid,count);
    data[516+128+1+18*64*36+i]=float4(location);
}
