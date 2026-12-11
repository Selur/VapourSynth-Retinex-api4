// SSE2 kernels: 2 doubles per vector.
#include <cstring>
#include <math.h>
#include <emmintrin.h>
#include "Kernels.h"

namespace retinex
{
namespace
{

struct V
{
    typedef __m128d T;
    static const int L = 2;
    static T set1(FLType a) { return _mm_set1_pd(a); }
    static T loadu(const FLType *p) { return _mm_loadu_pd(p); }
    static void storeu(FLType *p, T a) { _mm_storeu_pd(p, a); }
    static T add(T a, T b) { return _mm_add_pd(a, b); }
    static T mul(T a, T b) { return _mm_mul_pd(a, b); }
    static T div(T a, T b) { return _mm_div_pd(a, b); }
    // a where g <= 0, else b
    static T select_le0(T g, T a, T b)
    {
        const T m = _mm_cmple_pd(g, _mm_setzero_pd());
        return _mm_or_pd(_mm_and_pd(m, a), _mm_andnot_pd(m, b));
    }
    static void transpose(T *r)
    {
        const T t0 = _mm_unpacklo_pd(r[0], r[1]);
        r[1] = _mm_unpackhi_pd(r[0], r[1]);
        r[0] = t0;
    }
};

#include "kernels_impl.hpp"

}

const Kernels kernels_sse2 = { horizontal<V, 4>, vertical<V>, combine<V>, horizontal_multi<V, 4>, msr_strips<V> };

}
