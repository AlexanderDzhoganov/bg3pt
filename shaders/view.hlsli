#ifndef BG3PT_VIEW
#define BG3PT_VIEW
// BG3 build 7854485. Each row corresponds to 16 consecutive bytes.
struct Lighting {float4 row[25];};
struct Camera {float4 row[14];};
struct Viewport {float4 row[3];};
float3 inWorld(float3 v, float3 right, float3 up, float3 forward) {
    return v.x * right + v.y * up + v.z * forward;
}
float3 decodeNormal(float2 encoded) {
    float2 s = (encoded * 2.0 - 1.0)*1.7777;
    float k = 2.0 / (1.0 + dot(s,s));
    return float3(k*s,1.0-k);
}
float3 cameraRay(float2 uv, float3 p0, float3 p1, float3 p2) {
    return p0 + (p1-p0)*(uv.x*0.5) + (p2-p0)*(uv.y*0.5);
}
#endif
