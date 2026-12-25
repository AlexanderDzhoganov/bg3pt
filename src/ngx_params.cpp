// The NGX parameter object uses the platform C++ ABI. Build this single
// translation unit with the MS ABI when cross-compiling Windows from Linux.
#include <nvsdk_ngx_params.h>

extern "C" {
#define VALUE(name, type)                                                                                    \
    void ptSet##name(NVSDK_NGX_Parameter* p, const char* key, type value) {                                  \
        p->Set(key, value);                                                                                  \
    }                                                                                                        \
    NVSDK_NGX_Result ptGet##name(const NVSDK_NGX_Parameter* p, const char* key, type* value) {               \
        return p->Get(key, value);                                                                           \
    }
VALUE(Float, float)
VALUE(Int, int)
VALUE(UInt, unsigned int)
VALUE(Pointer, void*)
#undef VALUE
void ptReset(NVSDK_NGX_Parameter* p) {
    p->Reset();
}
}
