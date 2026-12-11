// NEON kernels (AArch64): 2 doubles per vector.
#include <cstring>
#include <math.h>
#include <arm_neon.h>
#include "Kernels.h"

namespace retinex
{
namespace
{

struct V
{
    typedef float64x2_t T;
    static const int L = 2;
    static T set1(FLType a) { return vdupq_n_f64(a); }
    static T loadu(const FLType *p) { return vld1q_f64(p); }
    static void storeu(FLType *p, T a) { vst1q_f64(p, a); }
    static T add(T a, T b) { return vaddq_f64(a, b); }
    static T mul(T a, T b) { return vmulq_f64(a, b); }
    static T div(T a, T b) { return vdivq_f64(a, b); }
    // a where g <= 0, else b
    static T select_le0(T g, T a, T b) { return vbslq_f64(vclezq_f64(g), a, b); }
    static void transpose(T *r)
    {
        const T t0 = vzip1q_f64(r[0], r[1]);
        r[1] = vzip2q_f64(r[0], r[1]);
        r[0] = t0;
    }
};

#include "kernels_impl.hpp"

}

const Kernels kernels_neon = { horizontal<V, 4>, vertical<V>, combine<V>, horizontal_multi<V, 4>, msr_strips<V> };

}
