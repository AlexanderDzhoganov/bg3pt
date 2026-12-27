#ifndef BG3PT_BEAM
#define BG3PT_BEAM
// One ray per 2x2 footprint. Cycle through all four full-grid centres.
// Adjacent depth layers use different corners, so an entire light shaft
// never jumps from one side of the footprint to the other at once.
uint2 beamCorner(uint frame,uint z) {
    uint phase=frame^z^(z>>2);
    return uint2((phase^(phase>>1))&1,(phase>>1)&1);
}
float2 beamOffset(uint frame,uint z) {
    return float2(beamCorner(frame,z))-0.5;
}
// Prefer the same row, then the same column. The tracer and the
// reconstruction must agree on which open column received the ray.
uint openCorner(uint k,uint z,uint4 ends) {
    if(z<=ends[k])return k;
    return z<=ends[k^1]?k^1:(z<=ends[k^2]?k^2:(k^3));
}
#endif
