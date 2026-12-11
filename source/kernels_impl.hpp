/*
* Retinex filter - VapourSynth plugin
* Copyright (C) 2014  mawen1250
*
* This program is free software: you can redistribute it and/or modify
* it under the terms of the GNU General Public License as published by
* the Free Software Foundation, either version 3 of the License, or
* (at your option) any later version.
*
* This program is distributed in the hope that it will be useful,
* but WITHOUT ANY WARRANTY; without even the implied warranty of
* MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
* GNU General Public License for more details.
*
* You should have received a copy of the GNU General Public License
* along with this program.  If not, see <http://www.gnu.org/licenses/>.
*/


// Recursive Gaussian and combine kernels for one vector type V; included inside an anonymous namespace by every SIMD file.
// V provides: type T, lane count L, set1, loadu, storeu, add, mul, select_le0 and an L x L transpose.
// Every lane computes ((B*x + B1*P1) + B2*P2) + B3*P3 like the C code, so all tiers give identical results.


template < class V >
inline typename V::T gauss_step(typename V::T x, typename V::T p1, typename V::T p2, typename V::T p3, const typename V::T *b)
{
    return V::add(V::add(V::add(V::mul(b[0], x), V::mul(b[1], p1)), V::mul(b[2], p2)), V::mul(b[3], p3));
}

template < class V >
inline typename V::T load_column(const FLType *p, int stride)
{
    alignas(64) FLType t[V::L];
    for (int r = 0; r < V::L; r++)
        t[r] = p[r * stride];
    return V::loadu(t);
}

template < class V >
inline void store_column(FLType *p, int stride, typename V::T v)
{
    alignas(64) FLType t[V::L];
    V::storeu(t, v);
    for (int r = 0; r < V::L; r++)
        p[r * stride] = t[r];
}

// Horizontal filter of K*L rows at once: lanes are rows, L x L blocks are transposed in registers.
template < class V, int K >
void horizontal_rows(FLType *out, const FLType *in, int width, int stride, const typename V::T *b)
{
    typedef typename V::T T;
    const int L = V::L;
    T p1[K], p2[K], p3[K];
    T c[K][L];
    int i, k, r, t;

    for (k = 0; k < K; k++)
    {
        const T x = load_column<V>(in + k * L * stride, stride);
        store_column<V>(out + k * L * stride, stride, x);
        p1[k] = p2[k] = p3[k] = x;
    }

    for (i = 1; i + L <= width; i += L)
    {
        for (k = 0; k < K; k++)
        {
            for (r = 0; r < L; r++)
                c[k][r] = V::loadu(in + (k * L + r) * stride + i);
            V::transpose(c[k]);
        }
        for (t = 0; t < L; t++)
        {
            for (k = 0; k < K; k++)
            {
                const T y = gauss_step<V>(c[k][t], p1[k], p2[k], p3[k], b);
                p3[k] = p2[k];
                p2[k] = p1[k];
                p1[k] = y;
                c[k][t] = y;
            }
        }
        for (k = 0; k < K; k++)
        {
            V::transpose(c[k]);
            for (r = 0; r < L; r++)
                V::storeu(out + (k * L + r) * stride + i, c[k][r]);
        }
    }
    for (; i < width; i++)
    {
        for (k = 0; k < K; k++)
        {
            const T y = gauss_step<V>(load_column<V>(in + k * L * stride + i, stride), p1[k], p2[k], p3[k], b);
            p3[k] = p2[k];
            p2[k] = p1[k];
            p1[k] = y;
            store_column<V>(out + k * L * stride + i, stride, y);
        }
    }

    for (k = 0; k < K; k++)
        p1[k] = p2[k] = p3[k] = load_column<V>(out + k * L * stride + width - 1, stride);

    for (i = width - 2; i - L + 1 >= 0; i -= L)
    {
        const int base = i - L + 1;
        for (k = 0; k < K; k++)
        {
            for (r = 0; r < L; r++)
                c[k][r] = V::loadu(out + (k * L + r) * stride + base);
            V::transpose(c[k]);
        }
        for (t = L - 1; t >= 0; t--)
        {
            for (k = 0; k < K; k++)
            {
                const T y = gauss_step<V>(c[k][t], p1[k], p2[k], p3[k], b);
                p3[k] = p2[k];
                p2[k] = p1[k];
                p1[k] = y;
                c[k][t] = y;
            }
        }
        for (k = 0; k < K; k++)
        {
            V::transpose(c[k]);
            for (r = 0; r < L; r++)
                V::storeu(out + (k * L + r) * stride + base, c[k][r]);
        }
    }
    for (; i >= 0; i--)
    {
        for (k = 0; k < K; k++)
        {
            const T y = gauss_step<V>(load_column<V>(out + k * L * stride + i, stride), p1[k], p2[k], p3[k], b);
            p3[k] = p2[k];
            p2[k] = p1[k];
            p1[k] = y;
            store_column<V>(out + k * L * stride + i, stride, y);
        }
    }
}

// Scalar horizontal filter of single rows, the same arithmetic as the C code.
inline void horizontal_scalar(FLType *output, const FLType *input, int height, int width, int stride, const FLType B, const FLType B1, const FLType B2, const FLType B3)
{
    for (int j = 0; j < height; j++)
    {
        const int lower = stride * j;
        const int upper = lower + width;
        int i = lower;
        FLType P0, P1, P2, P3;
        output[i] = P3 = P2 = P1 = input[i];
        for (i++; i < upper; i++)
        {
            P0 = B * input[i] + B1 * P1 + B2 * P2 + B3 * P3;
            P3 = P2;
            P2 = P1;
            P1 = P0;
            output[i] = P0;
        }
        i--;
        P3 = P2 = P1 = output[i];
        for (i--; i >= lower; i--)
        {
            P0 = B * output[i] + B1 * P1 + B2 * P2 + B3 * P3;
            P3 = P2;
            P2 = P1;
            P1 = P0;
            output[i] = P0;
        }
    }
}

template < class V, int K >
void horizontal(FLType *output, const FLType *input, int height, int width, int stride, const FLType B, const FLType B1, const FLType B2, const FLType B3)
{
    const typename V::T b[4] = { V::set1(B), V::set1(B1), V::set1(B2), V::set1(B3) };
    int j = 0;

    for (; j + K * V::L <= height; j += K * V::L)
        horizontal_rows<V, K>(output + j * stride, input + j * stride, width, stride, b);
    for (; j + V::L <= height; j += V::L)
        horizontal_rows<V, 1>(output + j * stride, input + j * stride, width, stride, b);
    if (j < height)
        horizontal_scalar(output + j * stride, input + j * stride, height - j, width, stride, B, B1, B2, B3);
}

// Horizontal filter for n coefficient sets, row group by row group, so each input row group is read from memory once.
template < class V, int K >
void horizontal_multi(FLType *const *outputs, const FLType *input, int n, const FLType *coef, int height, int width, int stride)
{
    int j = 0, s;

    for (; j + K * V::L <= height; j += K * V::L)
    {
        for (s = 0; s < n; s++)
        {
            const typename V::T b[4] = { V::set1(coef[4 * s]), V::set1(coef[4 * s + 1]), V::set1(coef[4 * s + 2]), V::set1(coef[4 * s + 3]) };
            horizontal_rows<V, K>(outputs[s] + j * stride, input + j * stride, width, stride, b);
        }
    }
    for (; j + V::L <= height; j += V::L)
    {
        for (s = 0; s < n; s++)
        {
            const typename V::T b[4] = { V::set1(coef[4 * s]), V::set1(coef[4 * s + 1]), V::set1(coef[4 * s + 2]), V::set1(coef[4 * s + 3]) };
            horizontal_rows<V, 1>(outputs[s] + j * stride, input + j * stride, width, stride, b);
        }
    }
    if (j < height)
    {
        for (s = 0; s < n; s++)
            horizontal_scalar(outputs[s] + j * stride, input + j * stride, height - j, width, stride, coef[4 * s], coef[4 * s + 1], coef[4 * s + 2], coef[4 * s + 3]);
    }
}

// One row of the vertical filter: out = B*x + B1*p1 + B2*p2 + B3*p3 per column.
template < class V >
inline void vertical_row(FLType *out, const FLType *x, const FLType *p1, const FLType *p2, const FLType *p3, int width,
    const typename V::T *b, const FLType B, const FLType B1, const FLType B2, const FLType B3)
{
    int i = 0;
    for (; i + V::L <= width; i += V::L)
        V::storeu(out + i, gauss_step<V>(V::loadu(x + i), V::loadu(p1 + i), V::loadu(p2 + i), V::loadu(p3 + i), b));
    for (; i < width; i++)
        out[i] = B * x[i] + B1 * p1[i] + B2 * p2[i] + B3 * p3[i];
}

template < class V >
void vertical(FLType *output, const FLType *input, int height, int width, int stride, const FLType B, const FLType B1, const FLType B2, const FLType B3)
{
    const typename V::T b[4] = { V::set1(B), V::set1(B1), V::set1(B2), V::set1(B3) };
    int j;

    if (output != input)
        memcpy(output, input, sizeof(FLType) * width);

    for (j = 0; j < height; j++)
    {
        FLType *o0 = output + stride * j;
        const FLType *o1 = j < 1 ? o0 : o0 - stride;
        const FLType *o2 = j < 2 ? o1 : o1 - stride;
        const FLType *o3 = j < 3 ? o2 : o2 - stride;
        vertical_row<V>(o0, input + stride * j, o1, o2, o3, width, b, B, B1, B2, B3);
    }

    for (j = height - 1; j >= 0; j--)
    {
        FLType *o0 = output + stride * j;
        const FLType *o1 = j >= height - 1 ? o0 : o0 + stride;
        const FLType *o2 = j >= height - 2 ? o1 : o1 + stride;
        const FLType *o3 = j >= height - 3 ? o2 : o2 + stride;
        vertical_row<V>(o0, o0, o1, o2, o3, width, b, B, B1, B2, B3);
    }
}

// One row segment of odata *= gauss <= 0 ? 1 : idata / gauss + 1, with the kFirstScale and kLastScale steps; the last also tracks min and max.
template < class V >
inline void combine_row(FLType *o, const FLType *g, const FLType *s, int width, int flags, FLType scount, FLType &mn, FLType &mx)
{
    const typename V::T one = V::set1(1);
    int i = 0;
    for (; i + V::L <= width; i += V::L)
    {
        const typename V::T gv = V::loadu(g + i);
        const typename V::T sel = V::select_le0(gv, one, V::add(V::div(V::loadu(s + i), gv), one));
        V::storeu(o + i, flags & kFirstScale ? sel : V::mul(V::loadu(o + i), sel));
    }
    for (; i < width; i++)
    {
        const FLType sel = g[i] <= 0 ? 1 : s[i] / g[i] + 1;
        o[i] = flags & kFirstScale ? sel : o[i] * sel;
    }
    if (flags & kLastScale)
    {
        for (i = 0; i < width; i++)
        {
            const FLType v = log(o[i]) / scount;
            o[i] = v;
            mn = v < mn ? v : mn;
            mx = v > mx ? v : mx;
        }
    }
}

// Vertical filter of w columns of src (row stride stride) into strip (row stride kStripWidth), as the in-place C filter computes them.
template < class V >
void vertical_strip(FLType *strip, const FLType *src, int height, int w, int stride, const FLType *coef)
{
    const FLType B = coef[0], B1 = coef[1], B2 = coef[2], B3 = coef[3];
    const typename V::T b[4] = { V::set1(B), V::set1(B1), V::set1(B2), V::set1(B3) };
    const int ss = kStripWidth;
    int j;

    memcpy(strip, src, sizeof(FLType) * w);
    for (j = 0; j < height; j++)
    {
        FLType *o0 = strip + ss * j;
        const FLType *o1 = j < 1 ? o0 : o0 - ss;
        const FLType *o2 = j < 2 ? o1 : o1 - ss;
        const FLType *o3 = j < 3 ? o2 : o2 - ss;
        vertical_row<V>(o0, src + stride * j, o1, o2, o3, w, b, B, B1, B2, B3);
    }
    for (j = height - 1; j >= 0; j--)
    {
        FLType *o0 = strip + ss * j;
        const FLType *o1 = j >= height - 1 ? o0 : o0 + ss;
        const FLType *o2 = j >= height - 2 ? o1 : o1 + ss;
        const FLType *o3 = j >= height - 3 ? o2 : o2 + ss;
        vertical_row<V>(o0, o0, o1, o2, o3, w, b, B, B1, B2, B3);
    }
}

// Vertical filters of all n scales and their combine per strip of kStripWidth columns, then odata = log(product) / n.
template < class V >
void msr_strips(FLType *odata, FLType *const *gauss, const FLType *idata, FLType *strip, int n, const FLType *coef, int height, int width, int stride, FLType *minmax)
{
    const FLType scount = static_cast<FLType>(n);
    FLType mn = minmax[0], mx = minmax[1];
    for (int c0 = 0; c0 < width; c0 += kStripWidth)
    {
        const int w = width - c0 < kStripWidth ? width - c0 : kStripWidth;
        for (int s = 0; s < n; s++)
        {
            const int flags = (s == 0 ? kFirstScale : 0) | (s == n - 1 ? kLastScale : 0);
            vertical_strip<V>(strip, gauss[s] + c0, height, w, stride, coef + 4 * s);
            for (int j = 0; j < height; j++)
                combine_row<V>(odata + stride * j + c0, strip + kStripWidth * j, idata + stride * j + c0, w, flags, scount, mn, mx);
        }
    }
    minmax[0] = mn;
    minmax[1] = mx;
}

// odata *= gauss <= 0 ? 1 : idata / gauss + 1
template < class V >
void combine(FLType *odata, const FLType *gauss, const FLType *idata, int height, int width, int stride)
{
    const typename V::T one = V::set1(1);
    for (int j = 0; j < height; j++)
    {
        FLType *o = odata + stride * j;
        const FLType *g = gauss + stride * j;
        const FLType *s = idata + stride * j;
        int i = 0;
        for (; i + V::L <= width; i += V::L)
        {
            const typename V::T gv = V::loadu(g + i);
            const typename V::T q = V::add(V::div(V::loadu(s + i), gv), one);
            V::storeu(o + i, V::mul(V::loadu(o + i), V::select_le0(gv, one, q)));
        }
        for (; i < width; i++)
            o[i] *= g[i] <= 0 ? 1 : s[i] / g[i] + 1;
    }
}
