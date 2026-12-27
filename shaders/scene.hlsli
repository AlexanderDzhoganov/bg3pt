#ifndef BG3PT_SCENE
#define BG3PT_SCENE
#include "view.hlsli"
#include "sampling.hlsli"

struct Constants {
    uint2 size;
    uint frame,history;
    float3 previousOrigin; // previous camera position in current camera-relative world space
    uint mode;
    uint2 tiles;
    uint strideX,strideY;
    uint cells,listSize,lightCount,projectorCount;
    uint candidates,spatial,flags,alphaBase;
    uint cookieCount;
    float3 previousForward;
    float4 previousRight,previousUp; // inverse projection axes and NDC jitter
};
#include "sources.hlsli"
#ifdef BG3PT_FORWARD
[[vk::binding(0,7)]] StructuredBuffer<Constants> forwardFrame;
#define params forwardFrame[0]
#else
[[vk::push_constant]] ConstantBuffer<Constants> params;
#endif
// Resolve and queued GI can use a fixed pilot layout. Keep the
// inline path independent of the specialization constants.
#ifdef BG3PT_SPECIALIZE_RESOLVE
[[vk::constant_id(0)]] const bool standardResolve=false;
#else
static const bool standardResolve=false;
#endif
#if defined(BG3PT_SPECIALIZE_RESOLVE) || defined(BG3PT_GI_PREPARE) || defined(BG3PT_GI_FINISH)
[[vk::constant_id(1)]] const bool threePixelTiles=false;
#else
static const bool threePixelTiles=false;
#endif
uint lightingMode(){return standardResolve?8u:params.mode;}
[[vk::binding(0)]] ConstantBuffer<Lighting> world;
[[vk::binding(1)]] ConstantBuffer<Camera> cam;
[[vk::binding(2)]] ConstantBuffer<Viewport> viewport;
[[vk::binding(3)]] ConstantBuffer<ClusterParameters> grid;
[[vk::binding(4)]] StructuredBuffer<float> exposure;
[[vk::binding(5)]] StructuredBuffer<uint4> clusters;
[[vk::binding(6)]] StructuredBuffer<uint> indices;
[[vk::binding(7)]] StructuredBuffer<Light> lights;
[[vk::binding(8)]] StructuredBuffer<Projector> projectors;
[[vk::binding(9)]] Texture2D<float2> normals;
[[vk::binding(10)]] Texture2D<float4> base;
[[vk::binding(11)]] Texture2D<float4> material;
[[vk::binding(12)]] Texture2D<float> depth;
[[vk::binding(13)]] Texture2D<float2> motion;
[[vk::binding(14)]] RaytracingAccelerationStructure scene;
[[vk::binding(15)]] StructuredBuffer<float4> vertices;

#define BG3PT_ALPHA_BASE params.alphaBase
#include "opacity.hlsli"

#ifdef BG3PT_FIBER
[[vk::binding(BG3PT_FIBER)]] Texture2D<float4> fiberData;
#endif

struct Surface {
#ifdef BG3PT_FIBER
    uint fiber;
    float scatter;
#endif
    float3 p,n,v;
    float3 diffuse,f0;
    float rough,depth;
    uint kind,channel;
};

float3 worldRay(uint2 pixel) {
    float2 uv=((pixel+0.5)/float2(params.size)-viewport.row[0].zw)/viewport.row[0].xy;
    return cameraRay(uv,world.row[7].xyz,world.row[8].xyz,world.row[9].xyz);
}
float3 normalAt(uint2 pixel) {
    return safeNormal(inWorld(decodeNormal(normals[pixel]),world.row[3].xyz,world.row[4].xyz,world.row[5].xyz));
}
float viewDepth(float3 p) {return dot(world.row[5].xyz,p);}
bool project(float3 p,out uint2 pixel) {
    float d=viewDepth(p);
    float2 xy=float2(dot(world.row[3].xyz,p),dot(world.row[4].xyz,p));
    float2 ndc=xy*float2(cam.row[4].x,cam.row[5].y)/max(1e-6,d)+cam.row[6].xy;
    float2 uv=(0.5+ndc*float2(0.5,-0.5))*viewport.row[0].xy+viewport.row[0].zw;
    pixel=min(uint2(saturate(uv)*params.size),params.size-1);
    return d>cam.row[12].x && all(uv>=0) && all(uv<1);
}
// A thin surface receives light on either side. Keep the same response
// for direct lighting, primary GI and diffuse paths continued at a hit.
static const float thinTransmission=0.43;
#ifdef BG3PT_FIBER
#include "sky_layout.hlsli"
float4 profileRow(uint i){
    return asfloat(uint4(materialAtlas[i],materialAtlas[i+1],materialAtlas[i+2],materialAtlas[i+3]));
}
float3 sheetTransmission(float4 layer,float3 albedo) {
    uint i=PROFILE_START+16u*uint(round(saturate(layer.r)*255));
    float4 radius=profileRow(i);
    float3 tint=profileRow(i+4).rgb;
    float2 range=profileRow(i+8).xy;
    // Unused entries can contain NaNs. Never turn a missing material
    // into an opaque leaf or poison a reservoir with its coefficients.
    if(!all(isfinite(radius)) || !all(isfinite(tint)) || !all(isfinite(range)) ||
       radius.w<=0 || any(radius.xyz<0) || any(tint<0))return thinTransmission;
    // Integral of the normalized Burley diffusion profile outside a
    // disk of radius t. The texture describes thickness within an
    // authored interval. The table stores a radius of about ten
    // diffusion lengths in each channel, and a quarter-strength tint.
    float t=max(0,range.x+range.y*layer.b);
    float3 lengthScale=radius.xyz*(0.1*radius.w);
    float3 tail=exp(-t/max(1e-4,3*lengthScale));
    float3 through=saturate(tint*tail*(3+tail*tail));
    // The diffuse albedo modulates both hemispheres. Reserve the front
    // reflectance first so their sum cannot exceed the available flux.
    return min(through,(1-albedo)/max(1e-4,albedo));
}
#endif
float3 throughSheet(Surface s){
#ifdef BG3PT_FIBER
    if(s.kind==4)return float3(f16tof32(s.fiber&65535),f16tof32(s.fiber>>16),s.scatter);
#endif
    return thinTransmission;
}

Surface surfaceAt(uint2 pixel) {
    Surface s;
    float z=depth[pixel];
    float4 m=material[pixel];
    uint tags=uint(round(m.w*255));
    s.depth=z*cam.row[12].y;
    s.p=worldRay(pixel)*z;
    s.n=normalAt(pixel);
    s.v=safeNormal(-s.p);
    s.channel=(tags>>4)&7;
    s.kind=tags&7;
    float3 color=base[pixel].rgb;
#ifdef BG3PT_FIBER
    s.fiber=0;
    s.scatter=0;
    [branch] if(s.kind==4){
        float3 through=thinTransmission;
        [branch] if(params.flags&128u)through=sheetTransmission(fiberData[pixel],color);
        // Share the two strand registers. A hit is either a sheet or a fiber.
        s.fiber=f32tof16(through.r)|(f32tof16(through.g)<<16);
        s.scatter=through.b;
    }else if(s.kind>=5){
        uint4 bytes=uint4(round(saturate(fiberData[pixel])*255));
        s.fiber=bytes.r|(bytes.g<<8)|(bytes.b<<16)|(bytes.a<<24);
        s.scatter=m.z;
    }
#endif
    float metal=s.kind==5?0:m.z;
    s.diffuse=color*(1-metal);
    s.f0=lerp(0.16*m.y*m.y,color,metal);
    s.rough=clamp(m.x,0.07,1);
    return s;
}
bool sky(Surface s) {
    return s.depth<=0 || s.depth>=cam.row[12].y*0.99999;
}
bool inside(int2 p){
    return all(p>=0)&&all(p<int2(params.size));
}
int2 previousPixel(uint2 pixel) {
    return int2(floor(pixel+0.5-motion[pixel]));
}
bool consistent(Surface s, float z,uint oct,uint kind,bool temporal){
    // Motion already selects the previous pixel, but the depth stored there
    // is measured along the previous camera axis. Compare in that space too.
    float expected=temporal?dot(s.p-params.previousOrigin,params.previousForward):s.depth;
    return expected>0 && s.kind==kind && abs(expected-z)<max(0.065,expected*0.036) &&
           dot(s.n,unpackOct(oct))>0.83;
}
float offsetFor(float3 p){return clamp(0.00016*length(p),0.002,0.055);}

// A reprojected pilot only stores the surface class. Preserve the same
// proposal support there, even when the new leaf has a different thickness.
float backProbability(Surface s){return (s.kind==4||s.kind==5)?0.3:0;}
// Offset a transmitted ray onto its outgoing side.
float3 pathOrigin(Surface s,float3 direction){
    float side=dot(direction,s.n)<0?-1:1;
    return s.p+s.n*(offsetFor(s.p)*side);
}

float3 triangleNormal(uint tri,float3 towards){
    float3 a=vertices[3*tri].xyz;
    float3 b=vertices[3*tri+1].xyz;
    float3 c=vertices[3*tri+2].xyz;
    float3 n=safeNormal(cross(b-a,c-a));
    return dot(n,towards)<0?-n:n;
}

struct Hit {
    float distance;
    uint index,instance,offset;
    bool feedback,front;
    float2 bary;
    float3 normal;
};
Hit intersect(float3 origin,float3 direction,float limit,uint flags=RAY_FLAG_NONE) {
    RayDesc ray;
    ray.Origin=origin;
    ray.Direction=direction;
    ray.TMin=0.001;
    ray.TMax=max(0.001,limit);
    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(scene,flags,lightingMode()==11?3:7,ray);
    CHECK_BOUNCE(q,ray,params.size)
    Hit h;
    h.distance=65504;
    h.index=INVALID;
    h.instance=INVALID;
    h.feedback=false;
    h.front=false;
    h.offset=0;
    h.normal=0;
    h.bary=0;
    if(q.CommittedStatus()==COMMITTED_TRIANGLE_HIT){
        h.instance=q.CommittedInstanceIndex();
        h.front=q.CommittedTriangleFrontFace();
        h.feedback=feedbackInstance(q.CommittedInstanceID());
        h.distance=q.CommittedRayT();
        h.bary=q.CommittedTriangleBarycentrics();
        uint instance=triangleBase(q.CommittedInstanceID());
        h.offset=instance;
        h.index=instance+q.CommittedPrimitiveIndex()+q.CommittedGeometryIndex()*params.alphaBase;
        float3 n=triangleNormal(h.index,-direction);
        if(instance!=0)n=safeNormal(mul(n,(float3x3)q.CommittedWorldToObject3x4()));
        h.normal=dot(n,direction)>0?-n:n;
    }
    return h;
}
// Mask 8 holds authored sunlight blockers with no camera material.
// Exclude them from local lights, bounced paths and guide distances.
bool unblocked(Surface s,float3 direction,float lengthToLight,bool solar=false,float fixture=0) {
    float offset=offsetFor(s.p);
    float signN=dot(s.n,direction)<0?-1.0:1.0;
    RayDesc ray;
    ray.Origin=s.p+s.n*(offset*signN);
    ray.Direction=direction;
    ray.TMin=offset*0.5;
    ray.TMax=max(offset,lengthToLight-2*offset);
    RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> q;
    q.TraceRayInline(scene,RAY_FLAG_NONE,lightingMode()==11?3:(solar?15:7),ray);
    // A lantern cover can sit inside the emitter. Keep the whole ray
    // for solid geometry and at least its near half for cutouts.
    float limit=max(ray.TMax*.5,ray.TMax-fixture);
    CHECK_CUTOUT_IF(q,ray,params.size,fixture==0 || q.CandidateTriangleRayT()<=limit)
    return q.CommittedStatus()==COMMITTED_NOTHING;
}
// Burley diffuse and a GGX microfacet lobe. Both include the foreshortening
// term. No game radiance, shadow term or precomputed ambient factor enters.
struct Lobes {float3 diffuse,specular;};
float3 total(Lobes v) {return v.diffuse+v.specular;}
Lobes weighted(Lobes v,float3 w) {
    v.diffuse*=w;
    v.specular*=w;
    return v;
}
float ggxD(float nH,float alpha){
    float a2=alpha*alpha;
    float denom=(1-nH*nH)+nH*nH*a2;
    return a2*INV_PI/max(1e-11,denom*denom);
}
// Renormalised Disney diffuse (Lagarde and de Rousiers, section 3.2).
// The roughness stored in the material is perceptual, before GGX squaring.
// Share the same factors with cosine-sampled diffuse path continuation.
float diffuseResponse(float rough,float nV,float nL,float vH2){
    float delta=rough*(0.5+2*vH2)-1;
    float energy=lerp(1,1/1.51,rough);
    return energy*(1+delta*fifth(1-nL))*(1+delta*fifth(1-nV));
}
#ifdef BG3PT_FIBER
#include "fiber.hlsli"
#endif
Lobes bsdf(Surface s,float3 l) {
#ifdef BG3PT_FIBER
    [branch] if(s.kind==5)return fiberResponse(s,l);
#endif
    float nL=dot(s.n,l);
    float nV=max(0.035,dot(s.n,s.v));
    float3 h=safeNormal(l+s.v);
    float nH=saturate(dot(s.n,h)),vH=saturate(dot(s.v,h));
    float nl=max(0,nL);
    float a=s.rough*s.rough;
    float3 fresnel=s.f0+(1-s.f0)*fifth(1-vH);
    float scatter=diffuseResponse(s.rough,nV,nl,sq(vH));
    float3 trans=(s.kind==4||s.kind==5)?max(0,-nL)*throughSheet(s):0;
    float lambdaL=nV*sqrt(lerp(nl*nl,1,a*a));
    float lambdaV=nl*sqrt(lerp(nV*nV,1,a*a));
    float visibility=0.5/max(0.00001,lambdaL+lambdaV);
    Lobes result;
    result.specular=dot(s.n,s.v)>0 ? fresnel*(ggxD(nH,a)*visibility*nl) : 0;
#ifdef BG3PT_FIBER
    [branch] if(s.kind>=6)result.specular=clothResponse(s,result.specular,nH,nl,nV);
#endif
    result.diffuse=s.diffuse*(1-s.f0)*(INV_PI*(nl*scatter+trans));
    return result;
}
float3 specularAlbedo(Surface s){
    float3 albedo=s.f0+(max(1-s.rough,s.f0)-s.f0)*fifth(1-saturate(dot(s.n,s.v)));
#ifdef BG3PT_FIBER
    // RR's specular guide must describe the material, including the tint
    // of transmitted paths. A grazing card normal is not a strand mirror.
    [branch] if(s.kind==5){
        return fiberEscape*s.f0+fiberInternal(s,s.f0,1,1);
    }
    [branch] if(s.kind>=6){
        float3 sheen=clothColor(s);
        albedo=albedo*(1-0.9*clothCover(sheen))+0.45*sheen;
    }
#endif
    return albedo;
}
#endif
