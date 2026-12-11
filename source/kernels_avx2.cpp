// AVX2 kernels: 4 doubles per vector.
#include <cstring>
#include <math.h>
#include <immintrin.h>
#include "Kernels.h"

namespace retinex
{
namespace
{

struct V
{
    typedef __m256d T;
    static const int L = 4;
    static T set1(FLType a) { return _mm256_set1_pd(a); }
    static T loadu(const FLType *p) { return _mm256_loadu_pd(p); }
    static void storeu(FLType *p, T a) { _mm256_storeu_pd(p, a); }
    static T add(T a, T b) { return _mm256_add_pd(a, b); }
    static T mul(T a, T b) { return _mm256_mul_pd(a, b); }
    static T div(T a, T b) { return _mm256_div_pd(a, b); }
    // a where g <= 0, else b
    static T select_le0(T g, T a, T b) { return _mm256_blendv_pd(b, a, _mm256_cmp_pd(g, _mm256_setzero_pd(), _CMP_LE_OQ)); }
    static void transpose(T *r)
    {
        const T t0 = _mm256_unpacklo_pd(r[0], r[1]);
        const T t1 = _mm256_unpackhi_pd(r[0], r[1]);
        const T t2 = _mm256_unpacklo_pd(r[2], r[3]);
        const T t3 = _mm256_unpackhi_pd(r[2], r[3]);
        r[0] = _mm256_permute2f128_pd(t0, t2, 0x20);
        r[1] = _mm256_permute2f128_pd(t1, t3, 0x20);
        r[2] = _mm256_permute2f128_pd(t0, t2, 0x31);
        r[3] = _mm256_permute2f128_pd(t1, t3, 0x31);
    }
};

#include "kernels_impl.hpp"

}

const Kernels kernels_avx2 = { horizontal<V, 2>, vertical<V>, combine<V>, horizontal_multi<V, 2>, msr_strips<V> };

}
