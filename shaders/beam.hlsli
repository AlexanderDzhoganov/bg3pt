#ifndef BG3PT_BEAM
#define BG3PT_BEAM
// One ray per 2x2 footprint. Cycle through all four full-grid centres.
// Adjacent depth layers use different corners, so an entire light shaft
// never jumps from one side of the footprint to the other at once.
float2 beamOffset(uint frame,uint z) {
    uint phase=frame^z^(z>>2);
    return float2((phase^(phase>>1))&1,(phase>>1)&1)-0.5;
}
#endif
