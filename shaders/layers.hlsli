#ifndef BG3PT_SOURCE_LAYERS
#define BG3PT_SOURCE_LAYERS
float3 sourceLayers(float3 view,uint available) {
    float latitude=acos(clamp(view.y,-1,1))*INV_PI;
    float angle=atan2(view.z,view.x);
    float3 a=world.row[10].rgb, b=world.row[11].rgb;
    if(world.row[12].x==1){
        float2 uv=float2(0.5+(angle-world.row[12].z)*(0.5*INV_PI),latitude);
        a=world.row[12].y*((available&1)?backdropA.SampleLevel(longitude,uv,0).rgb:1);
    }
    if(world.row[12].w==1){
        float2 uv=float2(0.5+(angle-world.row[13].y)*(0.5*INV_PI),latitude);
        b=world.row[13].x*((available&2)?backdropB.SampleLevel(longitude,uv,0).rgb:1);
    }
    return max(0,lerp(a,b,skyBlend()));
}

#endif
