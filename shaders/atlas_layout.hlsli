#ifndef BG3PT_ATLAS_LAYOUT
#define BG3PT_ATLAS_LAYOUT
// Word offsets in TextureCache::atlas. A zero entry denotes a missing
// descriptor. Otherwise subtract one for the start of its 2D mask.
static const uint COOKIE_TABLE=32*(256*256+64*64);
static const uint MATERIAL_START=COOKIE_TABLE+8192;
#endif
