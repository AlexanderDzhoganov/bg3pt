#ifndef BG3PT_OPTICS
#define BG3PT_OPTICS
#ifndef SOLAR_STEPS
#define SOLAR_STEPS 10
#define VIEW_STEPS 16
#endif
// The atmosphere block describes lengths and inverse lengths in world
// units. We integrate it independently of BG3's prelit scattering volumes.
struct Atmosphere {
    float4 shell;         // ground, top, padding radius, scale
    float4 molecules;     // scale height and Rayleigh coefficients
    float4 aerosols;      // scale height and Mie scattering coefficients
    float4 extinction;    // Mie scattering + absorption
};
#ifdef BG3PT_SKY_PIXEL
[[vk::binding(0,5)]] ConstantBuffer<Atmosphere> air;
#else
[[vk::binding(1)]] ConstantBuffer<Atmosphere> air;
#endif

float2 relativeDensity(float height){
    return exp(-max(0,height)/float2(air.molecules.x,air.aerosols.x));
}
float3 thickness(float2 column) {
    return column.x*air.molecules.yzw+column.y*air.extinction.rgb;
}
// Solve the exit distance in radial coordinates. Avoid subtracting planet
// radii when the observer is in the lower atmosphere.
float escape(float radius,float radial) {
    float h=(air.shell.y-radius)*(air.shell.y+radius);
    float r=sqrt(max(0,radial*radial+h));
    return radial>0 ? h/max(1e-5,r+radial) : r-radial;
}
float3 towardsSun(float radius,float radial){
    if(radial<0 && radial*radial>(radius-air.shell.x)*(radius+air.shell.x))return 0;
    float lengthToSpace=escape(radius,radial);
    float2 column=0;
    // The part near the lower endpoint carries most of the density.
    // Quadratic spacing also resolves the narrow aerosol layer.
    const uint steps=SOLAR_STEPS;
    float begin=0;
    [loop] for(uint j=1;j<=steps;++j){
        float end=lengthToSpace*sq(j/float(steps));
        float t=0.5*(begin+end);
        float h=sqrt(max(0,radius*radius+t*(2*radial+t)))-air.shell.x;
        column+=relativeDensity(h)*(end-begin);
        begin=end;
    }
    return exp(-thickness(column));
}
float airDistance(float radius,float3 eye,float3 view) {
    float radial=dot(eye,view);
    float lengthToSpace=escape(radius,radial);
    // Stop at the near ground intersection for directions below the
    // horizon. The authored background still supplies boundary emission.
    float ground=(radius-air.shell.x)*(radius+air.shell.x);
    if(radial<0 && radial*radial>=ground)
        lengthToSpace=ground/max(1e-5,-radial+sqrt(max(0,radial*radial-ground)));
    return lengthToSpace;
}
#ifdef BG3PT_SCATTER_SKY
float3 incidentHeight(uint h){
    uint i=SKY_ISOTROPIC+3*h;
    return asfloat(uint3(environment[i],environment[i+1],environment[i+2]));
}
float3 incidentAir(float r) {
    if((options.layers&4)==0)return 0;
    float h=sqrt(saturate((r-air.shell.x)/(air.shell.y-air.shell.x)))*(SKY_HEIGHTS-1);
    uint k=min(uint(h),SKY_HEIGHTS-2);
    return lerp(incidentHeight(k),incidentHeight(k+1),h-k);
}
#endif
struct AirPath {
    float3 L,T;
#ifdef BG3PT_SCATTER_COLUMN
    float3 feedback;
#elif defined(BG3PT_SCATTER_SKY)
    float3 multiple;
#endif
};
AirPath integrateAir(float3 eye,float3 view,float3 sun,float distance) {
    float angle=clamp(dot(view,sun),-1,1);
    float molecularPhase=(3.0/16.0)*INV_PI*(1+sq(angle));
    float g=clamp(air.extinction.w,-0.95,0.95);
    float den=1+g*g-2*g*angle;
    float aerosolPhase=(0.25*INV_PI)*(1-g*g)*rsqrt(den)/den;
    float3 radiance=0,extra=0;
    float3 T=1;
    const uint steps=VIEW_STEPS;
    float begin=0;
    [loop] for(uint i=1;i<=steps;++i) {
        float end=distance*sq(i/float(steps));
        float3 p=eye+view*(0.5*(begin+end));
        float r=length(p);
        float2 column=relativeDensity(r-air.shell.x)*(end-begin);
        float3 optical=thickness(column);
        float3 attenuation=exp(-optical);
        // Analytic integral of the constant source over one segment.
        float3 integral=(1-attenuation)/max(1e-7,optical);
        float3 scatter=column.x*air.molecules.yzw*molecularPhase+
                       column.y*air.aerosols.yzw*aerosolPhase;
        radiance+=T*integral*scatter*towardsSun(r,dot(p,sun));
#ifdef BG3PT_SCATTER_COLUMN
        extra+=T*integral*(column.x*air.molecules.yzw+column.y*air.aerosols.yzw);
#elif defined(BG3PT_SCATTER_SKY)
        extra+=T*integral*(column.x*air.molecules.yzw+column.y*air.aerosols.yzw)*incidentAir(r);
#endif
        T*=attenuation;
        begin=end;
    }
    // The sky source has its own authored radiometric scale. The separate
    // collimated solar source is never integrated a second time as a texel.
    AirPath path;
    path.L=radiance*(world.row[15].x*10);
#ifdef BG3PT_SCATTER_COLUMN
    path.feedback=extra;
#elif defined(BG3PT_SCATTER_SKY)
    path.multiple=extra;
    path.L+=extra;
#endif
    path.T=T;
    return path;
}
float3 integratedSky(float radius,float3 eye,float3 view,float3 sun,float3 background){
    AirPath path=integrateAir(eye,view,sun,airDistance(radius,eye,view));
    return path.T*background+path.L;
}

bool airActive(){
    return air.shell.x>0 && air.shell.y>air.shell.x && air.molecules.x>0 &&
           air.aerosols.x>0 && world.row[15].x>0;
}
float3 observer(){
    float3 eye=world.row[6].xyz+float3(0,air.shell.x+100,0);
    return clamp(length(eye),air.shell.x,air.shell.y)*safeNormal(eye);
}
#endif
