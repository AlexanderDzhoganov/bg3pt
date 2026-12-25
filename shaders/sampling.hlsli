#ifndef BG3PT_SAMPLING
#define BG3PT_SAMPLING

static const float PI=3.14159265359;
static const float INV_PI=0.31830988618;
static const uint INVALID=0xffffffff;

uint hash32(uint x) {
    x=(x^(x>>16))*0x7feb352d;
    x=(x^(x>>15))*0x846ca68b;
    return x^(x>>16);
}
float random01(inout uint state) {
    state=1664525u*state+1013904223u;
    return float(hash32(state)>>8)*(1.0/16777216);
}
float2 random2(inout uint state) {
    float x=random01(state);
    return float2(x,random01(state));
}
float luminance(float3 v) {
    return dot(v,float3(0.2126,0.7152,0.0722));
}
float3 safeNormal(float3 v) {
    return v*rsqrt(max(1.e-18,dot(v,v)));
}
float sq(float x) {return x*x;}
float fifth(float x) {return x*sq(sq(x));}
float2 sign2(float2 v){
    return float2(v.x<0?-1:1,v.y<0?-1:1);
}
uint packOct(float3 v) {
    float2 xy=v.xy/max(1e-8,dot(abs(v),float3(1,1,1)));
    if(v.z<0)xy=(1-abs(xy.yx))*sign2(xy);
    uint2 q=uint2(saturate(0.5+xy*0.5)*255+0.5);
    return q.x|(q.y<<8);
}
float3 unpackOct(uint bits) {
    float2 v=float2(bits&255,(bits>>8)&255)*(2.0/255)-1;
    float z=1-abs(v.x)-abs(v.y);
    return normalize(float3(z<0?(1-abs(v.yx))*sign2(v):v,z));
}
uint packRGBE(float3 rgb){
    float3 c=clamp(rgb,0,1e15);
    float m=max(c.x,max(c.y,c.z));
    if(m<1e-12)return 0;
    float e=ceil(log2(m));
    uint3 b=uint3(c*(255*exp2(-e))+0.5);
    return (uint(e+127)<<24)|(b.z<<16)|(b.y<<8)|b.x;
}
float3 unpackRGBE(uint p) {
    return float3(p&255,(p>>8)&255,(p>>16)&255)*(exp2(float(p>>24)-127.0)/255);
}
float3 tangentSample(float3 n,float3 v){
    float3 a=abs(n.z)<0.999?float3(0,0,1):float3(0,1,0);
    float3 x=normalize(cross(a,n));
    return x*v.x+cross(n,x)*v.y+n*v.z;
}
float2 uniformDisk(float2 u) {
    float s,c;
    sincos(2*PI*u.x,s,c);
    return float2(c,s)*sqrt(u.y);
}

float phase(float3 incoming,float3 forward,float g){
    float d=max(0.0001,1+g*g-2*g*dot(incoming,forward));
    return 0.25*INV_PI*(1-g*g)*rsqrt(d)/d;
}
float3 samplePhase(float3 axis,float g,float2 u){
    // Invert the Henyey-Greenstein CDF, falling back to its isotropic limit.
    float mu=2*u.y-1;
    if(abs(g)>0.001){
        float r=(1-g*g)/(1+g*mu);
        mu=clamp((1+g*g-r*r)/(2*g),-1,1);
    }
    return tangentSample(axis,float3(uniformDisk(float2(u.x,max(0,1-mu*mu))),mu));
}

// A resampled proposal represents M draws. Its stored multiplier W obeys
// W * target(selected) * M == sum of the streamed importance weights.
struct Stream {
    float sum;
    float mass;
    float selectedTarget;
};
bool choose(inout Stream r,float target,float weight,float mass,inout uint rng) {
    r.mass+=mass;
    r.sum+=weight;
    if(weight>0 && random01(rng)*r.sum<weight) {
        r.selectedTarget=target;
        return true;
    }
    return false;
}
float finalize(Stream r) {
    float denominator=r.selectedTarget*r.mass;
    return denominator>1e-18 && isfinite(r.sum)?r.sum/denominator:0;
}
#endif
