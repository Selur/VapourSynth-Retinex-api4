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


#include "Helper.h"
#include "Gaussian.h"
#include "MSR.h"


////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////


int MSRProcess::MSRKernel(FLType *odata, const FLType *idata, FLType *minmax) const
{
    int i, j, upper;

    //FLType FloorFL = 0;
    //FLType CeilFL = 1;

    size_t s, scount = d.sigma.size();
    bool all_positive = true;
    for (s = 0; s < scount; s++)
        all_positive = all_positive && d.sigma[s] > 0;

    if (all_positive)
    {
        // All scales at once: each source row and each column strip is read from memory once for all scales.
        std::vector<FLType *> gauss(scount);
        std::vector<FLType> coef(4 * scount);
        for (s = 0; s < scount; s++)
        {
            gauss[s] = d.pool.get(pcount);
            Recursive_Gaussian_Parameters(d.sigma[s], coef[4 * s], coef[4 * s + 1], coef[4 * s + 2], coef[4 * s + 3]);
        }
        const size_t strip_count = static_cast<size_t>(height) * retinex::kStripWidth;
        FLType *strip = d.pool.get(strip_count);
        const int n = static_cast<int>(scount);

        d.kernels->horizontal_multi(gauss.data(), idata, n, coef.data(), height, width, stride);
        FLType mm[2] = { FLType_MAX, -FLType_MAX };
        d.kernels->msr(odata, gauss.data(), idata, strip, n, coef.data(), height, width, stride, mm);
        if (minmax)
        {
            minmax[0] = mm[0];
            minmax[1] = mm[1];
        }

        d.pool.put(strip, strip_count);
        for (s = 0; s < scount; s++)
            d.pool.put(gauss[s], pcount);
        return 0;
    }

    FLType *gauss = d.pool.get(pcount);
    FLType B, B1, B2, B3;

    for (j = 0; j < height; j++)
    {
        i = stride * j;
        for (upper = i + width; i < upper; i++)
            odata[i] = 1;
    }

    for (s = 0; s < scount; s++)
    {
        if (d.sigma[s] > 0)
        {
            Recursive_Gaussian_Parameters(d.sigma[s], B, B1, B2, B3);
            d.kernels->horizontal(gauss, idata, height, width, stride, B, B1, B2, B3);
            d.kernels->vertical(gauss, gauss, height, width, stride, B, B1, B2, B3);
            d.kernels->combine(odata, gauss, idata, height, width, stride);
        }
        else
        {
            for (j = 0; j < height; j++)
            {
                i = stride * j;
                for (upper = i + width; i < upper; i++)
                    odata[i] *= FLType(2);
            }
        }
    }

    for (j = 0; j < height; j++)
    {
        i = stride * j;
        for (upper = i + width; i < upper; i++)
            odata[i] = log(odata[i]) / static_cast<FLType>(scount);
    }

    if (minmax)
    {
        minmax[0] = FLType_MAX;
        minmax[1] = -FLType_MAX;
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

    d.pool.put(gauss, pcount);

    return 0;
}


// Finds the map from [min, max] of odata, narrowed by the lower_thr/upper_thr tails of its histogram, to [Floor, Ceil];
// round adds 0.5 to the offset for the conversion to integers. Returns false (cb.copy) if odata is flat.
bool MSRProcess::ColorBalanceParams(const FLType *odata, FLType min, FLType max, FLType Floor, FLType Ceil, bool round, ColorBalance &cb) const
{
    int i, j, upper;
    FLType offset, gain;

    if (max <= min)
    {
        // Identity map: callers may apply it to the source
        cb.copy = true;
        cb.gain = 1;
        cb.offset = 0;
        cb.Floor = -FLType_MAX;
        cb.Ceil = FLType_MAX;
        return false;
    }

    const bool thr = d.lower_thr > 0 || d.upper_thr > 0;

    if (thr)
    {
        int h, HistBins = d.HistBins;
        int Count, MaxCount;

        int *Histogram = vs_aligned_malloc<int>(sizeof(int)*HistBins, Alignment);
        memset(Histogram, 0, sizeof(int)*HistBins);

        gain = (HistBins - 1) / (max - min);
        offset = -min * gain;

        for (j = 0; j < height; j++)
        {
            i = stride * j;
            for (upper = i + width; i < upper; i++)
            {
                Histogram[static_cast<int>(odata[i] * gain + offset)]++;
            }
        }

        gain = (max - min) / (HistBins - 1);
        offset = min;

        Count = 0;
        MaxCount = static_cast<int>(width*height*d.lower_thr + 0.5);

        for (h = 0; h < HistBins; h++)
        {
            Count += Histogram[h];
            if (Count > MaxCount) break;
        }

        min = h * gain + offset;

        Count = 0;
        MaxCount = static_cast<int>(width*height*d.upper_thr + 0.5);

        for (h = HistBins - 1; h >= 0; h--)
        {
            Count += Histogram[h];
            if (Count > MaxCount) break;
        }

        max = h * gain + offset;

        vs_aligned_free(Histogram);
    }

    cb.copy = false;
    cb.Floor = thr ? Floor : -FLType_MAX;
    cb.Ceil = thr ? Ceil : FLType_MAX;
    cb.gain = (Ceil - Floor) / (max - min);
    cb.offset = -min * cb.gain + Floor;
    if (round)
        cb.offset = cb.offset + FLType(0.5);

    return true;
}


////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
