#ifndef BG3PT_INSTANCE_OFFSET
#define BG3PT_INSTANCE_OFFSET
// Auxiliary camera instances store an exact triangle index. RigidPool
// uses the highest 2^20 values for aligned blocks of 64 triangles.
bool feedbackInstance(uint code) { return code<0xf00000u; }
uint triangleBase(uint code) {
    return !feedbackInstance(code) ? (code-0xf00000u)*64u : code;
}
#endif
