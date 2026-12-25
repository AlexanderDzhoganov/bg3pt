#ifndef BG3PT_DIRECTION
#define BG3PT_DIRECTION
// Visible GGX half-vectors sampled via a spherical cap. The stretch
// is isotropic, so use the surface normal as the axis in world space.
// Dupuy and Benyoub, Sampling Visible GGX Normals with Spherical Caps.
float3 ggxDirection(Surface s,float2 u) {
    float a=s.rough*s.rough;
    float nv=dot(s.n,s.v);
    float3 v=safeNormal(a*s.v+((1-a)*nv)*s.n);
    float z=1-u.y*(1+clamp(dot(v,s.n),-1,1));
    float3 cap=tangentSample(s.n,float3(uniformDisk(float2(u.x,max(0,1-z*z))),z));
    float3 sum=v+cap;
    float3 h=safeNormal(a*sum+((1-a)*max(0,dot(sum,s.n)))*s.n);
    return reflect(-s.v,h);
}
float ggxDensity(Surface s,float3 l) {
    float a=s.rough*s.rough;
    float nv=saturate(dot(s.n,s.v));
    float projected=nv+sqrt(lerp(nv*nv,1,a*a));
    float nh=saturate(dot(s.n,safeNormal(l+s.v)));
    return ggxD(nh,a)/(2*projected);
}
float3 sampleDirection(Surface s,out float pdf,inout uint rng) {
    float pSpec=dot(s.n,s.v)>0?
        clamp(luminance(s.f0)/max(1e-5,luminance(s.diffuse+s.f0)),0.1,0.93):0;
    float2 u=random2(rng);
    float back=backProbability(s);
    float choice=random01(rng);
#ifdef BG3PT_FIBER
    [branch] if(s.kind==5)return sampleFiber(s,u,choice,pdf);
#endif
    bool glossy=choice<pSpec;
    bool transmitted=choice>=1-(1-pSpec)*back;
    float3 l=glossy?ggxDirection(s,u):tangentSample(transmitted?-s.n:s.n,float3(uniformDisk(u),sqrt(1-u.y)));
    float nL=dot(s.n,l);
    // A reflected microfacet sample below the surface contributes zero.
    // Only the explicit transmission proposal covers the back hemisphere.
    pdf=transmitted?max(0,-nL)*INV_PI*(1-pSpec)*back:
        (nL<=0?0:lerp(nL*INV_PI*(1-back),ggxDensity(s,l),pSpec));
    return l;
}

// Returns the G-buffer pixel only if the traced endpoint is the first
// visible surface. Do not fetch an occluding object's material.
bool visibleEndpoint(float3 position, float z, out uint2 pixel, out bool onscreen) {
    onscreen=project(position,pixel);
    float visibleZ=depth[pixel]*cam.row[12].y;
    return onscreen && abs(visibleZ-z)<max(0.06,0.008*z);
}
#endif
