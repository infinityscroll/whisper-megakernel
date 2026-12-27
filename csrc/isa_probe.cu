// Compile-only feature checks. Not linked to the decoder, never benchmarked as a variant.
extern "C" __global__ void probe(const unsigned *src, unsigned *dst) {
#if WMK_PROBE == 1
    unsigned r[8];
    asm volatile("ld.global.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
      : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7]) : "l"(src));
    for (int i=0;i<8;i++) dst[i]=r[i];
#elif WMK_PROBE == 2
    auto *p = reinterpret_cast<const unsigned long long*>(src);
    unsigned long long result;
    asm volatile("fma.rn.f32x2 %0,%1,%2,%3;" : "=l"(result) : "l"(p[0]),"l"(p[1]),"l"(p[2]));
    *reinterpret_cast<unsigned long long*>(dst) = result;
#elif WMK_PROBE == 3
    auto *p = reinterpret_cast<const float*>(src);
    float result;
    asm volatile("max.f32 %0,%1,%2,%3;" : "=f"(result) : "f"(p[0]),"f"(p[1]),"f"(p[2]));
    *reinterpret_cast<float*>(dst) = result;
#elif WMK_PROBE == 4
    unsigned x, y, z, w;
    asm("ld.global.L1::no_allocate.v4.b32 {%0,%1,%2,%3}, [%4];"
        : "=r"(x), "=r"(y), "=r"(z), "=r"(w) : "l"(src));
    dst[0]=x+y+z+w;
#elif WMK_PROBE == 5
    asm volatile("prefetch.global.L2 [%0];" : : "l"(src));
#else
#error Missing WMK_PROBE selector
#endif
}
