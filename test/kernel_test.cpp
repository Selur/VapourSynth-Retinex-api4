// Checks every SIMD tier bit-exactly against the C kernels and times them at 1920x1080 (kernel_test [--bench]).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
#include "Kernels.h"

using namespace retinex;

namespace
{

void coefficients(double sigma, FLType &B, FLType &B1, FLType &B2, FLType &B3)
{
    const double q = sigma < 2.5 ? 3.97156 - 4.14554 * sqrt(1 - 0.26891 * sigma) : 0.98711 * sigma - 0.96330;
    const double b0 = 1.57825 + 2.44413 * q + 1.4281 * q * q + 0.422205 * q * q * q;
    const double b1 = 2.44413 * q + 2.85619 * q * q + 1.26661 * q * q * q;
    const double b2 = -(1.4281 * q * q + 1.26661 * q * q * q);
    const double b3 = 0.422205 * q * q * q;
    B = static_cast<FLType>(1 - (b1 + b2 + b3) / b0);
    B1 = static_cast<FLType>(b1 / b0);
    B2 = static_cast<FLType>(b2 / b0);
    B3 = static_cast<FLType>(b3 / b0);
}

struct Plane
{
    int width, height, stride;
    std::vector<FLType> data;
    Plane(int w, int h) : width(w), height(h), stride((w + 7) / 8 * 8 + 8), data(size_t(stride) * h) {}
};

void fill(Plane &p, std::mt19937 &rng, bool with_zeros)
{
    std::uniform_real_distribution<double> u(0, 1);
    for (auto &v : p.data)
        v = static_cast<FLType>(with_zeros && u(rng) < 0.05 ? (u(rng) < 0.5 ? 0 : -u(rng)) : u(rng));
}

bool same(const Plane &a, const Plane &b)
{
    for (int j = 0; j < a.height; j++)
        if (memcmp(&a.data[size_t(j) * a.stride], &b.data[size_t(j) * b.stride], sizeof(FLType) * a.width))
            return false;
    return true;
}

int check(Isa isa)
{
    const Kernels *c = getKernels(Isa::C), *k = getKernels(isa);
    const int sizes[][2] = { { 1, 1 }, { 2, 3 }, { 3, 2 }, { 7, 5 }, { 8, 8 }, { 9, 17 }, { 17, 33 }, { 33, 1 }, { 1, 40 },
        { 64, 64 }, { 100, 37 }, { 721, 481 }, { 1920, 1080 } };
    const double sigmas[] = { 0.5, 25, 80, 250 };
    std::mt19937 rng(1234);
    int fails = 0;

    for (const auto &s : sizes)
    {
        for (double sigma : sigmas)
        {
            FLType B, B1, B2, B3;
            coefficients(sigma, B, B1, B2, B3);
            Plane in(s[0], s[1]), a(s[0], s[1]), b(s[0], s[1]);
            fill(in, rng, false);

            c->horizontal(a.data.data(), in.data.data(), in.height, in.width, in.stride, B, B1, B2, B3);
            k->horizontal(b.data.data(), in.data.data(), in.height, in.width, in.stride, B, B1, B2, B3);
            if (!same(a, b)) { printf("  %s horizontal %dx%d sigma %g differs\n", isaName(isa), s[0], s[1], sigma); fails++; }

            c->vertical(a.data.data(), in.data.data(), in.height, in.width, in.stride, B, B1, B2, B3);
            k->vertical(b.data.data(), in.data.data(), in.height, in.width, in.stride, B, B1, B2, B3);
            if (!same(a, b)) { printf("  %s vertical %dx%d sigma %g differs\n", isaName(isa), s[0], s[1], sigma); fails++; }

            c->vertical(a.data.data(), a.data.data(), a.height, a.width, a.stride, B, B1, B2, B3);
            k->vertical(b.data.data(), b.data.data(), b.height, b.width, b.stride, B, B1, B2, B3);
            if (!same(a, b)) { printf("  %s vertical in place %dx%d sigma %g differs\n", isaName(isa), s[0], s[1], sigma); fails++; }

        }

        for (int n = 1; n <= 4; n++)
        {
            Plane in(s[0], s[1]), oa(s[0], s[1]), ob(s[0], s[1]);
            fill(in, rng, false);
            std::vector<FLType> coef(4 * n);
            std::vector<Plane> ga, gb;
            std::vector<FLType *> pa, pb;
            for (int i = 0; i < n; i++)
            {
                coefficients(sigmas[(i + 1) % 4], coef[4 * i], coef[4 * i + 1], coef[4 * i + 2], coef[4 * i + 3]);
                ga.emplace_back(s[0], s[1]);
                gb.emplace_back(s[0], s[1]);
            }
            for (int i = 0; i < n; i++)
            {
                pa.push_back(ga[i].data.data());
                pb.push_back(gb[i].data.data());
            }
            c->horizontal_multi(pa.data(), in.data.data(), n, coef.data(), in.height, in.width, in.stride);
            k->horizontal_multi(pb.data(), in.data.data(), n, coef.data(), in.height, in.width, in.stride);
            for (int i = 0; i < n; i++)
                if (!same(ga[i], gb[i])) { printf("  %s horizontal_multi n %d %dx%d differs\n", isaName(isa), n, s[0], s[1]); fails++; break; }
            std::vector<FLType> strip(size_t(s[1]) * kStripWidth);
            FLType ma[2] = { 1e300, -1e300 }, mb[2] = { 1e300, -1e300 };
            c->msr(oa.data.data(), pa.data(), in.data.data(), strip.data(), n, coef.data(), in.height, in.width, in.stride, ma);
            k->msr(ob.data.data(), pb.data(), in.data.data(), strip.data(), n, coef.data(), in.height, in.width, in.stride, mb);
            if (!same(oa, ob)) { printf("  %s msr n %d %dx%d differs\n", isaName(isa), n, s[0], s[1]); fails++; }
            if (ma[0] != mb[0] || ma[1] != mb[1]) { printf("  %s msr min/max n %d %dx%d differs\n", isaName(isa), n, s[0], s[1]); fails++; }
        }

        Plane g(s[0], s[1]), src(s[0], s[1]), a(s[0], s[1]), b(s[0], s[1]);
        fill(g, rng, true);
        fill(src, rng, false);
        fill(a, rng, false);
        b.data = a.data;
        c->combine(a.data.data(), g.data.data(), src.data.data(), a.height, a.width, a.stride);
        k->combine(b.data.data(), g.data.data(), src.data.data(), b.height, b.width, b.stride);
        if (!same(a, b)) { printf("  %s combine %dx%d differs\n", isaName(isa), s[0], s[1]); fails++; }
    }
    return fails;
}

template < class F >
double ms(F f)
{
    double best = 1e30;
    for (int r = 0; r < 7; r++)
    {
        const auto t0 = std::chrono::steady_clock::now();
        f();
        best = std::min(best, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    }
    return best;
}

void bench(Isa isa)
{
    const Kernels *k = getKernels(isa);
    std::mt19937 rng(99);
    Plane in(1920, 1080), out(1920, 1080), o(1920, 1080);
    fill(in, rng, false);
    fill(o, rng, false);
    FLType B, B1, B2, B3;
    coefficients(80, B, B1, B2, B3);
    const double h = ms([&] { k->horizontal(out.data.data(), in.data.data(), in.height, in.width, in.stride, B, B1, B2, B3); });
    const double v = ms([&] { k->vertical(out.data.data(), out.data.data(), in.height, in.width, in.stride, B, B1, B2, B3); });
    const double c = ms([&] { k->combine(o.data.data(), out.data.data(), in.data.data(), in.height, in.width, in.stride); });
    std::vector<FLType> strip(size_t(in.height) * kStripWidth);
    std::vector<FLType> coef(12);
    const double sig[3] = { 25, 80, 250 };
    Plane g0(1920, 1080), g1(1920, 1080), g2(1920, 1080);
    FLType *g[3] = { g0.data.data(), g1.data.data(), g2.data.data() };
    for (int s = 0; s < 3; s++)
        coefficients(sig[s], coef[4 * s], coef[4 * s + 1], coef[4 * s + 2], coef[4 * s + 3]);
    const double m = ms([&] {
        k->horizontal_multi(g, in.data.data(), 3, coef.data(), in.height, in.width, in.stride);
        FLType mm[2] = { 1e300, -1e300 };
        k->msr(o.data.data(), g, in.data.data(), strip.data(), 3, coef.data(), in.height, in.width, in.stride, mm);
    });
    printf("  %-8s horizontal %6.2f ms  vertical %6.2f ms  combine %5.2f ms  msr (3 scales) %6.2f ms\n", isaName(isa), h, v, c, m);
}

}

int main(int argc, char **argv)
{
    const bool do_bench = argc > 1 && !strcmp(argv[1], "--bench");
    int fails = 0;
    Isa isa;
    for (int opt = 1; opt <= 3; opt++)
    {
        if (!selectIsa(opt, &isa))
            continue;
        const int f = check(isa);
        printf("%s: %s\n", isaName(isa), f ? "FAILED" : "identical to C");
        fails += f;
    }
    if (do_bench)
    {
        printf("1920x1080, sigma 80, best of 7:\n");
        bench(Isa::C);
        for (int opt = 1; opt <= 3; opt++)
            if (selectIsa(opt, &isa))
                bench(isa);
        std::mt19937 rng(5);
        Plane p(1920, 1080);
        fill(p, rng, false);
        for (auto &v : p.data)
            v += 1;
        volatile FLType sink = 0;
        const double l = ms([&] {
            FLType s = 0;
            for (auto v : p.data)
                s += log(v);
            sink = s;
        });
        printf("  scalar log over the plane: %.2f ms\n", l);
    }
    return fails ? 1 : 0;
}
