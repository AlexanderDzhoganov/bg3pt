// Zig 0.15's GNU target provides __dso_handle but does not link crtbeginS.
// Run this DSO's registered C++ destructors before dlclose unmaps their code.
// glibc removes completed callbacks, including on process shutdown.
extern "C" void* __dso_handle;
extern "C" void __cxa_finalize(void*);

__attribute__((destructor)) static void retireLayer() {
    __cxa_finalize(&__dso_handle);
}
