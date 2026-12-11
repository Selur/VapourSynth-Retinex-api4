// Plain C++ kernels: the reference for every SIMD tier.
#include "Gaussian.h"

namespace retinex
{
namespace
{

void combine_c(FLType *odata, const FLType *gauss, const FLType *idata, int height, int width, int stride)
{
    for (int j = 0; j < height; j++)
    {
        int i = stride * j;
        for (const int upper = i + width; i < upper; i++)
            odata[i] *= gauss[i] <= 0 ? 1 : idata[i] / gauss[i] + 1;
    }
}

void horizontal_multi_c(FLType *const *outputs, const FLType *input, int n, const FLType *coef, int height, int width, int stride)
{
    for (int s = 0; s < n; s++)
        Recursive_Gaussian2D_Horizontal(outputs[s], input, height, width, stride, coef[4 * s], coef[4 * s + 1], coef[4 * s + 2], coef[4 * s + 3]);
}

// Whole-plane passes in the order of the original filter.
void msr_c(FLType *odata, FLType *const *gauss, const FLType *idata, FLType *, int n, const FLType *coef, int height, int width, int stride, FLType *minmax)
{
    int i, j, upper;

    for (j = 0; j < height; j++)
    {
        i = stride * j;
        for (upper = i + width; i < upper; i++)
            odata[i] = 1;
    }
    for (int s = 0; s < n; s++)
    {
        Recursive_Gaussian2D_Vertical(gauss[s], gauss[s], height, width, stride, coef[4 * s], coef[4 * s + 1], coef[4 * s + 2], coef[4 * s + 3]);
        combine_c(odata, gauss[s], idata, height, width, stride);
    }
    for (j = 0; j < height; j++)
    {
        i = stride * j;
        for (upper = i + width; i < upper; i++)
            odata[i] = log(odata[i]) / static_cast<FLType>(n);
    }
    for (j = 0; j < height; j++)
    {
        i = stride * j;
        for (upper = i + width; i < upper; i++)
        {
            minmax[0] = Min(minmax[0], odata[i]);
            minmax[1] = Max(minmax[1], odata[i]);
        }
    }
}

}

const Kernels kernels_c = { Recursive_Gaussian2D_Horizontal, Recursive_Gaussian2D_Vertical, combine_c, horizontal_multi_c, msr_c };

}
