// Both cached meshes and position-only feedback draws use the same
// index base and UV conversion as the original vertex stream.
uint vertexIndex(uint vertex){
    uint address=cfg.first+vertex*cfg.indexSize;
    uint index=indexStream.Load(address&~3u);
    if(cfg.indexSize==2)index=(index>>((address&2)*8))&65535;
    index+=asuint(cfg.base);
    return index;
}
float2 readUV(uint index){
    uint addr=cfg.uvStart+cfg.uvStride*index;
    if(cfg.format==2)return asfloat(texStream.Load2(addr));
    uint v=texStream.Load(addr);
    if(cfg.format==3)return float2(v&65535,v>>16)/65535.0;
    if(cfg.format==4)return max(-1.0,float2(int(v<<16)>>16,int(v)>>16)/32767.0);
    return deltaUV(v);
}
