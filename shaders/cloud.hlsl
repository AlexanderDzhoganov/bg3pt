#include "sampling.hlsli"
#include "view.hlsli"

struct TimeInfo { float x; };
struct Weather {float4 row[16];};
struct Frame {uint2 size; uint number,reuse,mode,authored;};
[[vk::push_constant]] ConstantBuffer<Frame> frame;
[[vk::binding(0)]] ConstantBuffer<Lighting> world;
[[vk::binding(1)]] ConstantBuffer<Weather> weather;
[[vk::binding(2)]] StructuredBuffer<float> exposure;
[[vk::binding(3)]] Texture2D<float> farDepth;
[[vk::binding(4)]] Texture3D<float4> shape;
[[vk::binding(5)]] Texture3D<float4> detail;
[[vk::binding(6)]] Texture2D<float4> coverageA;
[[vk::binding(7)]] Texture2D<float4> coverageB;
[[vk::binding(8)]] SamplerState repeatLinear;
[[vk::binding(9),vk::image_format("rgba16f")]] RWTexture2D<float4> composite;
[[vk::binding(10)]] StructuredBuffer<uint4> previousCloud;
[[vk::binding(11)]] RWStructuredBuffer<uint4> nextCloud;
[[vk::binding(12)]] RWStructuredBuffer<uint> skyBuffer;
[[vk::binding(13)]] ConstantBuffer<TimeInfo> clockData;
[[vk::binding(14)]] StructuredBuffer<uint> clearEnvironment;

#include "daylight.hlsli"
#define BG3PT_CLOUD_SOURCE
#include "sky_scatter.hlsli"

float3 skySource(float3 view){
    return unpackRGBE(clearEnvironment[CLOUD_SKY+skyIndex(view)])+scatteredSun(view);
}
float3 directSource(){
    return asfloat(uint3(clearEnvironment[CLOUD_SOLAR],clearEnvironment[CLOUD_SOLAR+1],
                         clearEnvironment[CLOUD_SOLAR+2]));
}

// Keep the actual ray basis with the completed GPU history. There is no
// dependency on the CPU being able to map an engine constants buffer.
uint viewOffset(){return frame.size.x*frame.size.y+SKY_SIZE.x*SKY_SIZE.y;}
float4 sourceState(){
    return float4(directSource()/max(exposure[0],1e-9),skyBlend());
}
void saveView(){
    uint base=viewOffset();
    float3 sun=world.row[0].xyz;
    nextCloud[base]=asuint(float4(weather.row[0].xyz,sun.x));
    nextCloud[base+1]=asuint(float4(weather.row[1].xyz,sun.y));
    nextCloud[base+2]=asuint(float4(weather.row[3].xyz,sun.z));
    nextCloud[base+3]=asuint(float4(weather.row[4].xyz,clockData.x));
    nextCloud[base+4]=asuint(sourceState());
}
// Project the chosen collision, accounting for the wind motion of the
// density volume since the previous cloud dispatch. The environment
// already uses a fixed world-space grid independent of camera rotation.
bool previousCell(float3 view,float pick,uint base,uint2 extent,inout uint2 cell) {
    uint i=viewOffset();
    float4 right=asfloat(previousCloud[i]);
    float4 up=asfloat(previousCloud[i+1]);
    float4 axis=asfloat(previousCloud[i+2]);
    float4 camera=asfloat(previousCloud[i+3]);
    float4 old=asfloat(previousCloud[i+4]);
    float4 current=sourceState();
    float dt=clockData.x-camera.w;
    if(abs(dt)>0.5 || any(abs(old-current)>0.08*max(0.01,max(old,current))) ||
       length(float3(right.w,up.w,axis.w)-world.row[0].xyz)>0.02)return false;
    float3 offset=weather.row[4].xyz-camera.xyz;
    offset.xz-=float2(world.row[0].w,world.row[1].w)*world.row[2].w*(0.003*weather.row[14].y*dt);
    if(dot(offset,offset)>sq(0.05*pick))return false;
    if(base)return true;
    float3 v=view*pick+offset;
    float z=dot(v,axis.xyz);
    float2 scale=float2(dot(right.xyz,right.xyz),dot(up.xyz,up.xyz));
    if(z<=0 || any(scale<1e-7))return false;
    // The two orthogonal basis vectors already include the FOV scale.
    float2 uv=0.5+float2(0.5,-0.5)*float2(dot(v,right.xyz),dot(v,up.xyz))
                    *dot(axis.xyz,axis.xyz)/(z*scale);
    if(!(all(uv>=0) && all(uv<1)))return false;
    cell=min(extent-1,uint2(uv*extent));
    return true;
}
float3 interpolateDome(uint offset,float3 dir) {
    float2 uv=float2(frac(atan2(dir.z,dir.x)*(0.5*INV_PI)),saturate(dir.y));
    float2 xy=uv*SKY_SIZE-0.5;
    int2 cell=int2(floor(xy));
    float2 w=frac(xy);
    float3 value=0;
    [unroll]for(int y=0;y<2;++y){
        [unroll]for(int x=0;x<2;++x){
            int2 at=cell+int2(x,y);
            at.x&=SKY_SIZE.x-1;
            at.y=clamp(at.y,0,int(SKY_SIZE.y)-1);
            float weight=(x?w.x:1-w.x)*(y?w.y:1-w.y);
            value+=weight*unpackRGBE(clearEnvironment[offset+at.y*SKY_SIZE.x+at.x]);
        }
    }
    return value;
}

// The material describes a spherical shell, two wind-advected coverage
// images and two scales of volume noise. All distances are in world units.
float shellExit(float3 p,float3 l,float radius) {
    float q=dot(p,l);
    float h=radius*radius-dot(p,p);
    float root=sqrt(max(0,q*q+h));
    return q>0 ? h/max(1e-4,root+q) : root-q;
}
float density(float3 p, bool fine) {
    float radius=weather.row[9].w;
    float2 heights=weather.row[14].xy;
    float h=(length(p)-radius-heights.x)/(heights.y-heights.x);
    if(h<=0 || h>=1)return 0;
    float2 wind=float2(world.row[0].w,world.row[1].w)*clockData.x;
    float2 tc=p.xz*(0.5/max(1,weather.row[10].x))+0.5+weather.row[9].xy;
    tc-=wind*(weather.row[6].x*0.0005);
    tc.x=1-tc.x;
    float3 field=lerp(coverageA.SampleLevel(repeatLinear,tc,0).rgb,
                      coverageB.SampleLevel(repeatLinear,tc,0).rgb,skyBlend());
    float high=lerp(0.35,1,field.b);
    float profile=smoothstep(0,0.12,h)*(1-smoothstep(high*0.6,high,h));
    float3 uv=p/heights.y;
    uv.xz-=wind*world.row[2].w*0.003;
    float4 n=shape.SampleLevel(repeatLinear,uv,0);
    float erosion=dot(n,float4(0.48,0.25,0.17,0.10));
    if(fine){
        float3 grain=detail.SampleLevel(repeatLinear,uv*max(1,weather.row[11].y),0).rgb;
        erosion-=0.08*(1-dot(grain,1.0/3.0));
    }
    float d=profile*erosion-(1-field.r)*0.45;
    d=smoothstep(weather.row[11].x,weather.row[11].x+max(0.02,weather.row[11].z),d);
    return d*field.r*max(0,weather.row[10].w);
}
float phaseHG(float mu,float g) {
    float a=max(1e-4,1+g*g-2*g*mu);
    return (0.25*INV_PI)*(1-g*g)*rsqrt(a)/a;
}
float phase(float mu) {
    float forward=clamp(weather.row[12].z,0,0.86);
    float backward=clamp(weather.row[12].w,-0.75,0);
    return 0.8*phaseHG(mu,forward)+0.2*phaseHG(mu,backward);
}

struct Proposal {
    uint seed;
    float3 key,sky,bounce;
    float3 sunDir,skyDir;
    float importance;
};
Proposal propose(uint seed,float3 view){
    Proposal p;
    p.seed=seed;
    float3 solarAxis=world.row[0].xyz;
    p.sunDir=safeNormal(tangentSample(solarAxis,float3(uniformDisk(random2(seed))*0.0046,1)));
    // Scatter into the full sphere. The proposal is exactly the mixture
    // of phase functions, so the first phase and its PDF cancel.
    float g=random01(seed)<0.8 ? clamp(weather.row[12].z,0,0.86):clamp(weather.row[12].w,-0.75,0);
    p.skyDir=samplePhase(view,g,random2(seed));
    float3 power=directSource();
    p.key=frame.mode==7 ? 0 : power*phase(dot(view,p.sunDir));
    p.sky=frame.mode!=6 && p.skyDir.y>0 ? skySource(p.skyDir):0;
    p.bounce=frame.mode==6 ? 0 : power*phase(dot(p.skyDir,p.sunDir));
    p.importance=max(1e-6,luminance(p.key+p.sky+0.5*p.bounce));
    return p;
}
void reuse(uint4 old,float3 view,inout Proposal chosen,inout Stream stream,inout uint rng){
    if((old.z>>24)==0 || dot(unpackOct(old.z),view)<0.98)return;
    Proposal p=propose(old.x,view);
    float m=min(5u,old.z>>24);
    if(choose(stream,p.importance,p.importance*asfloat(old.y)*m,m,rng))chosen=p;
}
float transmission(float3 start,float3 dir,float sigma,inout uint rng){
    float d=shellExit(start,dir,weather.row[9].w+weather.row[14].y);
    float stepSize=min(d,4*(weather.row[14].y-weather.row[14].x))/4;
    float phase=random01(rng);
    float sum=0;
    [loop] for(uint j=0;j<4;++j)
        sum+=density(start+(j+phase)*stepSize*dir,false);
    return exp(-sigma*stepSize*sum);
}
// A second scattering event can see the sun even when the first event
// is inside the shadow of a cloud. Sample optical depth to that event.
// On escape retain the actual sky radiance beyond the cloud interface.
float3 scatterAgain(float3 position,Proposal p,float sigma,inout uint rng) {
    if(frame.mode==6)return 0;
    float3 dir=p.skyDir;
    float2 heights=weather.row[14].xy;
    float radius=weather.row[9].w;
    float d=shellExit(position,dir,radius+heights.y);
    float b=dot(position,dir);
    float gap=length(position)-radius-heights.x;
    float det=b*b-gap*(2*(radius+heights.x)+gap);
    if(b<0 && det>=0)d=min(d,max(0,-b-sqrt(det)));
    float ds=min(d,4*(heights.y-heights.x))/5;
    float jitter=random01(rng);
    float target=-log(max(1e-6,1-random01(rng)));
    [loop]for(uint k=0;k<5;++k){
        float3 next=position+dir*((k+jitter)*ds);
        target-=sigma*ds*density(next,false);
        if(target<=0)return p.bounce*transmission(next,p.sunDir,sigma,rng);
    }
    return p.sky;
}
// Trace a sun column per world-space cell. The grid moves in whole cells
// so the cloud shadows remain fixed to the level while the camera pans.
float shadowColumn(uint2 xy){
    float3 sun=world.row[0].xyz;
    float2 heights=weather.row[14].xy;
    if(sun.y<=0 || weather.row[6].y<=0 || heights.y<=heights.x)return 1;
    float3 p=weather.row[4].xyz;
    const float cell=SHADOW_SPAN/SHADOW_WIDTH;
    p.xz=(round(world.row[6].xz/cell)+float2(xy)+0.5-SHADOW_WIDTH*0.5)*cell;
    float a=max(0,shellExit(p,sun,weather.row[9].w+heights.x));
    float b=min(weather.row[10].x,shellExit(p,sun,weather.row[9].w+heights.y));
    if(b<=a)return 1;
    float ds=(b-a)/16;
    float sum=0;
    [loop] for(uint j=0;j<16;++j)
        sum+=density(p+sun*(a+(j+0.5)*ds),true);
    float sigma=5*max(0.01,weather.row[12].y)/(heights.y-heights.x);
    return exp(-sigma*ds*sum);
}
// Pick the actual collision with a streaming transmittance-weighted
// reservoir. Reuse light paths from the previous frame at that collision.
// Visibility is traced again through the current moving density field.
float4 traceCloud(float3 view,uint2 xy,uint2 extent,uint base) {
    uint index=base+xy.y*extent.x+xy.x;
    uint rng=hash32(index^hash32(frame.number+1789));
    float2 heights=weather.row[14].xy;
    float3 eye=weather.row[4].xyz;
    float3 radii=weather.row[9].w+float3(heights,0);
    float entry=max(0,shellExit(eye,view,radii.x));
    float exit=min(shellExit(eye,view,radii.y),weather.row[10].x);
    if(view.y<=0 || weather.row[6].y<=0 || exit<=entry || heights.y<=heights.x){
        nextCloud[index]=0;
        return 0;
    }
    float sigma=5*max(0.01,weather.row[12].y)/(heights.y-heights.x);
    const uint steps=20;
    float ds=(exit-entry)/steps;
    float T=1;
    float pick=entry;
    float jitter=frac(float(hash32(index+717u)>>8)*(1.0/16777216.0)+(frame.number%4096)*0.61803398875);
    [loop] for(uint k=0;k<steps && T>0.005;++k){
        float t=entry+(k+jitter)*ds;
        float rho=density(eye+view*t,true);
        float attenuation=exp(-rho*sigma*ds);
        float weight=T*(1-attenuation);
        T*=attenuation;
        if(random01(rng)*(1-T)<weight)pick=t;
    }
    float alpha=(1-T)*smoothstep(0,0.08,view.y);
    if(alpha<1e-4 || frame.mode==14){
        nextCloud[index]=0;
        return float4(0,0,0,frame.mode==14 ? alpha:0);
    }
    Proposal p=propose(hash32(rng),view);
    Stream r;
    r.mass=1;
    r.sum=r.selectedTarget=p.importance;
    uint4 prior=0;
    uint2 oldCell=xy;
    if(frame.reuse && previousCell(view,pick,base,extent,oldCell)){
        prior=previousCloud[base+oldCell.y*extent.x+oldCell.x];
        reuse(prior,view,p,r,rng);
        int2 delta=int2(round(uniformDisk(random2(rng))*2.5));
        int2 near=int2(oldCell)+delta;
        if(all(near>=0)&&all(near<int2(extent))&&any(delta))
            reuse(previousCloud[base+near.y*extent.x+near.x],view,p,r,rng);
    }
    float W=finalize(r);
    float3 position=eye+pick*view;
    float3 direct=p.key*transmission(position,p.sunDir,sigma,rng);
    float3 indirect=scatterAgain(position,p,sigma,rng);
    float3 front=interpolateDome(CLOUD_FRONT,view);
    float3 airT=interpolateDome(CLOUD_TRANSMISSION,view);
    // F + T[(1-a)B + aC] = (1-a)(F + TB) + a(F + TC).
    // Only the second term is written to the premultiplied cloud buffer.
    float3 radiance=(front+airT*(direct+indirect)*W)*alpha;
    // Keep history in scene units. An exposure change must not leave a
    // bright trail when a camera moves into the shade.
    float oldAlpha=((prior.z>>16)&255)/255.0;
    if((prior.z>>24) && dot(view,unpackOct(prior.z))>0.9998){
        float history=0.9*(1-smoothstep(0.03,0.20,abs(oldAlpha-alpha)));
        radiance=lerp(radiance,unpackRGBE(prior.w)*exposure[0],history);
        alpha=lerp(alpha,oldAlpha,history);
    }
    radiance=all(isfinite(radiance))?clamp(radiance,0,63000):0;
    uint tags=packOct(view)|(uint(alpha*255+0.5)<<16)|(uint(r.mass)<<24);
    nextCloud[index]=uint4(p.seed,asuint(W),tags,packRGBE(radiance/max(1e-9,exposure[0])));
    return float4(radiance,alpha);
}

[numthreads(8,8,1)]
void main(uint2 xy:SV_DispatchThreadID) {
    if(all(xy==0))saveView();
    if(xy.y>=frame.size.y) {
        xy.y-=frame.size.y;
        if(any(xy>=SKY_SIZE))return;
        if(all(xy<SHADOW_WIDTH)) {
            uint col=xy.y*SHADOW_WIDTH+xy.x;
            // A level can disable volume shadows even when it supplies
            // no projected mask. Retain the unscaled column for diagnostics
            // and for projection, which can run more than once per field.
            float transmission=shadowColumn(xy);
            float strength=frame.authored?saturate(world.row[15].z):1;
            skyBuffer[RAW_CLOUD_SHADOW+col]=asuint(transmission);
            skyBuffer[CLOUD_SHADOW+col]=asuint(lerp(1,transmission,strength));
        }
        float3 view=skyDirection((xy+0.5)/SKY_SIZE);
        float4 cloud=traceCloud(view,xy,SKY_SIZE,frame.size.x*frame.size.y);
        uint cell=xy.y*SKY_SIZE.x+xy.x;
        float3 clear=unpackRGBE(clearEnvironment[cell])+scatteredSun(view);
        skyBuffer[cell]=frame.mode==14 ? 0 : packRGBE(cloud.xyz+(1-cloud.w)*clear);
        return;
    }
    if(xy.x>=frame.size.x)return;
    if(farDepth[xy]<0.99999){
        nextCloud[xy.y*frame.size.x+xy.x]=0;
        composite[xy]=0;
        return;
    }
    float2 screen=((xy+0.5)/frame.size-0.5)*float2(2,-2);
    float3 view=normalize(weather.row[3].xyz+screen.x*weather.row[0].xyz+screen.y*weather.row[1].xyz);
    composite[xy]=traceCloud(view,xy,frame.size,0);
}
