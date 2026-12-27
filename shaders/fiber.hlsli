#ifndef BG3PT_FIBER_MODEL
#define BG3PT_FIBER_MODEL

// The fifth material class stores a world-space strand direction as two
// octahedral 12-bit coordinates in RGB8. The G-buffer surface normal still
// describes the outer surface of the bundle, independently of the axis.
float3 strandAxis(uint bits) {
    uint2 enc=uint2(((bits&255)<<4)|((bits>>12)&15),(((bits>>8)&15)<<8)|((bits>>16)&255));
    float2 xy=float2(enc)*(2.0/4095)-1;
    float z=1-abs(xy.x)-abs(xy.y);
    return safeNormal(float3(z<0?(1-abs(xy.yx))*sign2(xy):xy,z));
}
float fiberWidth(float roughness) {
    // A card covers many nearby fibers with different local inclinations.
    // Convolve their spread with the intrinsic longitudinal variance.
    float intrinsic=0.55*roughness*roughness;
    return min(sqrt(sq(intrinsic)+sq(0.085)),0.6);
}
float longitudinal(float x,float width) {
    return 0.39894228*exp(-0.5*sq(x/width))/width;
}
// Approximate a bundle of fibers by separable longitudinal and azimuthal
// lobes. Integration uses d(sin elevation) * d(azimuth). The projected
// cylinder area is already included, so multiplying by the card cosine
// again would erase the light on edge-on strands.
// The directions describe an unresolved bundle. Each extra traversal
// through the bundle loses energy to occlusion and higher-order scatter.
// This escape probability is an approximation for cards, calibrated
// against the range of direct and indirect responses on pale and dark hair.
static const float fiberEscape=0.41;
// Approximate the transmittance for one traversal with the authored
// pigment. TT crosses the fiber once. TRT crosses it again after an
// internal reflection, losing pigment and bundle throughput each time.
float3 fiberInternal(Surface s,float3 F,float tt,float trt) {
    float3 T=s.diffuse*fiberEscape;
    float back=(s.fiber>>24)*(1.0/255);
    return fiberEscape*(1-F)*(1-F)*T*(back*tt+T*F*trt);
}
// The guide and the broad lobe share the same reflectance. The
// pigment alone describes a single traversal through a strand.
float3 fiberDiffuseAlbedo(Surface s) {
    float3 pigment=s.diffuse;
    // Reserve the TT share before estimating the broad lobe. Light that
    // crosses only half the pigment is attenuated by sqrt(pigment).
    float available=1-sq(fiberEscape);
    float3 halfPath=sqrt(pigment);
    float3 multi=lerp(pigment,halfPath,0.20)*min(s.scatter,available);
    // A weak scatter channel on dyed cards can suppress even the outer
    // strands. Approximate their shorter paths, keeping part of the dye
    // chroma. Taper this fit away on black, pale or high-scatter fibers.
    float peak=max(pigment.r,max(pigment.g,pigment.b));
    float3 shallow=lerp(halfPath,pigment*rsqrt(max(.001,peak)),.4);
    float weight=min(available,13*peak)*saturate(1.5-3*peak);
    weight*=saturate(20*s.scatter)*(1-smoothstep(.28,.48,s.scatter));
    return max(multi,shallow*weight);
}
Lobes fiberResponse(Surface s,float3 l) {
    float3 t=strandAxis(s.fiber);
    float sinI=clamp(dot(t,l),-1,1);
    float sinO=clamp(dot(t,s.v),-1,1);
    float cosI=sqrt(saturate(1-sinI*sinI));
    float cosO=sqrt(saturate(1-sinO*sinO));
    float phi=clamp((dot(l,s.v)-sinI*sinO)/max(1e-4,cosI*cosO),-1,1);
    float h2=saturate(0.5+0.5*phi);
    float c=sqrt(h2);
    float y=sinI+sinO;
    float width=fiberWidth(s.rough);
    float3 F=s.f0+(1-s.f0)*fifth(1-sqrt(saturate(0.5+0.5*dot(l,s.v))));
    float3 through=1-F;
    // Each azimuthal profile integrates to one. The primary reflection
    // stays uncoloured. Passing through pigment tints both internal paths.
    float R=longitudinal(y+0.065*cosO,width)*c*0.25;
    float TT=longitudinal(y-0.032*cosO,0.8*width)*sq(1-h2)*(4*INV_PI/3);
    float TRT=longitudinal(y-0.098*cosO,2*width)*sq(h2)*(4*INV_PI/3);
    // Resolve which side of a bundle the light strikes. Project l and
    // v onto the cross section, keeping the length of the projected
    // card normal so fibers along the normal have no preferred side.
    float nt=dot(s.n,t);
    float side=clamp((dot(s.n,l)-nt*sinI)/max(.001,cosI),-1,1);
    float eye=clamp((dot(s.n,s.v)-nt*sinO)/max(.001,cosO),-1,1);
    // Mean cos(phi) under R, TT and TRT is 1/3, -2/3 and 2/3.
    // Subtract the corresponding mean of side before redistributing
    // each lobe, preserving its angular integral at fixed elevation.
    R*=1+.58*(side-eye/3);
    TT*=1+.58*(side+eye*(2.0/3));
    TRT*=1+.58*(side-eye*(2.0/3));
    Lobes f;
    f.specular=fiberEscape*F*R+fiberInternal(s,F,TT,TRT);
    // cosI / pi^2 integrates to one over the sphere. The signed
    // side term averages to zero on each ring around the strand.
    f.diffuse=fiberDiffuseAlbedo(s)*through*(cosI*INV_PI*INV_PI)*(1+.9*side);
    return f;
}
// The same attachment carries the authored sheen RGB on woven
// materials. At a cloth/metal transition the RGB already fades out.
float3 clothColor(Surface s){
    return float3(s.fiber&255,(s.fiber>>8)&255,(s.fiber>>16)&255)*(1.0/255);
}
float clothCover(float3 color){
    return saturate(3*max(color.x,max(color.y,color.z)));
}
// Sine-power microfacet density for fibers that tend to stand above
// their supporting surface (Estevez & Kulla, 2017). Include projected
// area in the visibility factor, as for the underlying GGX lobe.
float3 clothResponse(Surface s,float3 base,float nH,float nL,float nV) {
    float3 sheen=clothColor(s);
    float exponent=rcp(max(0.12,s.rough));
    float density=(2+exponent)*(0.5*INV_PI)*pow(saturate(1-nH*nH),0.5*exponent);
    float projection=0.25*nL/max(1e-4,nL+nV-nV*nL);
    // Include a broad reflection from the shorter fibers. This part
    // of the pile can return light even at a nearly normal half-vector.
    return base*(1-0.90*clothCover(sheen))+sheen*(density*projection+0.20*INV_PI*nL);
}
// Draw elevation from a broad sphere and a band about the specular
// cone. Retain support on the far side for transmitted light.
float3 sampleFiber(Surface s,float2 u,float choice,out float pdf){
    float3 t=strandAxis(s.fiber);
    float center=-dot(t,s.v);
    float radius=2*fiberWidth(s.rough)+0.08;
    float lo=max(-1,center-radius),hi=min(1,center+radius);
    const float narrow=.375;
    bool cone=choice<narrow;
    float z=cone?lerp(lo,hi,u.y):2*u.y-1;
    float band=(z>=lo && z<=hi)?1/(hi-lo):0;

    // Pair opposite azimuths at this elevation. The residual random
    // number is uniform within each branch. Favor the exposed side of
    // the bundle with the same factor in the joint density.
    float pick=cone?choice/narrow:(choice-narrow)/(1-narrow);
    float3 radial=tangentSample(t,float3(uniformDisk(float2(u.x,1)),0));
    float bias=.68*clamp(dot(radial,s.n),-1,1);
    float side=2*pick-1<bias?1:-1;
    pdf=lerp(.5,band,narrow)*(.5*INV_PI)*(1+side*bias);
    return t*z+radial*(side*sqrt(saturate(1-z*z)));
}
#endif
