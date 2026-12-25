// Integrate a unit single-scattering source and the response to a
// spatially uniform incident radiance. At the local solar elevation
// we need only one column through the atmosphere (Hillaire, 2020).
#include "sampling.hlsli"
#include "view.hlsli"
[[vk::binding(0)]] ConstantBuffer<Lighting> world;
[[vk::binding(2)]] RWStructuredBuffer<uint> environment;
#define SOLAR_STEPS 8
#define VIEW_STEPS 14
#define BG3PT_SCATTER_COLUMN
#include "optics.hlsli"
#include "sky_scatter.hlsli"

groupshared float3 source[64];
groupshared float3 throughput[64];
[numthreads(64,1,1)]
void main(uint level:SV_GroupID,uint lane:SV_GroupIndex) {
    // An equal-area spherical spiral includes both space and the ground.
    // Quadratic height intervals resolve the aerosols close to the surface.
    float3 energy=0,feedback=0;
    if(airActive()){
        float u=level/float(SKY_HEIGHTS-1);
        float r=lerp(air.shell.x,air.shell.y,u*u);
        float3 eye=float3(0,r,0);
        float mu=1-2*(lane+0.5)/64.0;
        float sine,cosine;
        sincos(2.39996323*lane,sine,cosine);
        float radial=sqrt(saturate(1-mu*mu));
        float3 dir=float3(cosine*radial,mu,sine*radial);
        float elevation=dot(safeNormal(observer()),safeNormal(world.row[24].xyz));
        float3 sun=float3(sqrt(saturate(1-elevation*elevation)),elevation,0);
        float distance=airDistance(r,eye,dir);
        AirPath path=integrateAir(eye,dir,sun,distance);
        energy=path.L;
        feedback=path.feedback;
        if(mu<0 && sq(mu*r)>=(r-air.shell.x)*(r+air.shell.x)){
            // Planetary boundary outside the scene. The neutral mean
            // ground reflectance is based on horizontal outdoor materials.
            float3 n=safeNormal(eye+dir*distance);
            float nl=saturate(dot(n,sun));
            float3 E=max(0,world.row[23].rgb*world.row[15].y);
            energy+=path.T*(0.135*INV_PI*nl)*towardsSun(air.shell.x,nl*air.shell.x)*E;
        }
    }
    source[lane]=energy;
    throughput[lane]=feedback;
    [unroll]for(uint stride=32;stride>0;stride>>=1){
        GroupMemoryBarrierWithGroupSync();
        if(lane<stride) {
            source[lane]+=source[lane+stride];
            throughput[lane]+=throughput[lane+stride];
        }
    }
    if(lane==0){
        // Both sums have quadrature weight 1/64. Every further order
        // scatters the same fraction of the incoming isotropic light.
        float3 L=source[0]/max(1e-3,64-throughput[0]);
        [unroll]for(uint i=0;i<3;++i)
            environment[SKY_ISOTROPIC+3*level+i]=asuint(isfinite(L[i])?max(0,L[i]):0);
    }
}
