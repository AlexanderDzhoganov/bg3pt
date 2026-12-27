#ifndef BG3PT_TEXCOORD
#define BG3PT_TEXCOORD
// A tile of zero has no usable coordinates. Low bits are available
// for textureless materials. One marks an uncached heightfield.
static const uint BLACK_BLOCKER=2u;
static const uint CAMERA_CUT=3u;
// Reserved atlas value for a surface that writes depth and passes light.
static const uint TRANSMITTING_TEXEL=0x01ffffffu;
static const uint MAP_TILE=2047u;
bool coverageHeader(uint header){return (header>>18)==2u;}
// The terrain tag is an arithmetic base, not a bit mask. Bit 24
// belongs to both that base and the 11-bit material slot number.
static const uint TERRAIN_BASE=0x71000000u;
uint terrainHeader(uint tile,uint2 ij){
    return tile?((TERRAIN_BASE+(tile<<16))|(ij.x<<8)|ij.y):1;
}
bool terrainHeaderValid(uint header){
    return header>=TERRAIN_BASE+(1u<<16) && header<TERRAIN_BASE+(1281u<<16);
}
uint terrainTile(uint header){return (header-TERRAIN_BASE)>>16;}
// Each triangle has three unused w components in the position stream.
// Encode one wrapped reference and two signed unwrapped deltas, preserving
// continuity when the material repeats across a triangle edge.
uint packDelta(float2 d){return f32tof16(d.x)|(f32tof16(d.y)<<16);}
uint3 encodeUV(uint tile,float2 a,float2 b,float2 c){
    uint2 anchor=uint2(round(frac(a)*1024.0))&1023;
    if(!tile || !all(isfinite(a)) || !all(abs(b-a)<65504) || !all(abs(c-a)<65504))return 0;
    return uint3((tile<<20)|(anchor.x<<10)|anchor.y,packDelta(b-a),packDelta(c-a));
}
// Vertex-painted cards retain eight bits per corner. The three-layer
// variants use 4+4, four use 3+3+2, five use 2+2+2+2, and two use 8.
// The signed UV deltas keep the half-float sign, exponent and four
// mantissa bits. Leave the normal material encoding unchanged.
uint shortDelta(float2 d) {
    return (f32tof16(d.x)>>6)|((f32tof16(d.y)>>6)<<10);
}
float2 expandDelta(uint bits) {
    return float2(f16tof32((bits&1023)<<6),f16tof32(((bits>>10)&1023)<<6));
}
uint paintWeights(float4 v,uint mode){
    v=saturate(v);
    if(mode==2){
        uint4 q=uint4(round(v*3));
        return q.x|(q.y<<2)|(q.z<<4)|(q.w<<6);
    }
    if(mode==1){
        uint3 q=uint3(round(v.xyz*float3(7,7,3)));
        return q.x|(q.y<<3)|(q.z<<6);
    }
    if(mode==3)return uint(round(v.x*255));
    uint2 q=uint2(round(v.xy*15));
    return q.x|(q.y<<4);
}
float4 unpackPaint(uint v,uint mode){
    if(mode==2)return float4(v&3,(v>>2)&3,(v>>4)&3,(v>>6)&3)/3.0;
    if(mode==1)return float4(v&7,(v>>3)&7,(v>>6)&3,0)/float4(7,7,3,1);
    if(mode==3)return float4((v&255)/255.0,0,0,0);
    return float4(v&15,(v>>4)&15,0,0)/15.0;
}
uint3 encodePaint(uint tile,uint mode,float2 a,float2 b,float2 c,float4 w0,float4 w1,float4 w2){
    if(!encodeUV(tile,a,b,c).x)return 0;
    // Two header bits describe the packing. Even the tallest painted
    // patch has at least two subtexel steps in the wrapped UV anchor.
    uint2 anchor=uint2(round(frac(a)*512.0))&511;
    uint header=(tile<<20)|(mode<<18)|(anchor.x<<9)|anchor.y;
    uint w=paintWeights(w0,mode)|(paintWeights(w1,mode)<<8)|(paintWeights(w2,mode)<<16);
    return uint3(header,shortDelta(b-a)|(w<<20),shortDelta(c-a)|((w>>12)<<20));
}
float2 deltaUV(uint v){return float2(f16tof32(v&65535),f16tof32(v>>16));}
#endif
