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


#ifndef MSR_H_
#define MSR_H_


#include "Helper.h"


////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////


const struct MSRPara
{
    std::vector<double> sigma;

    double lower_thr = 0.001;
    double upper_thr = 0.001;
    int HistBins = 4096;

    bool fulls = true;
    bool fulld = fulls;

    MSRPara() : sigma({ 25, 80, 250 }) {}
} MSRDefault;


////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////


class MSRData
    : public VSData
{
public:
    std::vector<double> sigma;

    double lower_thr = MSRDefault.lower_thr;
    double upper_thr = MSRDefault.upper_thr;
    int HistBins = MSRDefault.HistBins;

    bool fulls = MSRDefault.fulls;
    bool fulld = MSRDefault.fulld;

    const retinex::Kernels *kernels = nullptr;
    mutable PlanePool pool;

private:
    void fulls_select()
    {
        fulls = vi->format.colorFamily == cfRGB;
    }

public:
    MSRData(const VSAPI *_vsapi = nullptr, std::string _FunctionName = "MSR", std::string _NameSpace = "retinex")
        : VSData(_vsapi, _FunctionName, _NameSpace) {}

    virtual ~MSRData() {}

    virtual int arguments_process(const VSMap *in, VSMap *out)
    {
        int error;
        int i, m;

        node = vsapi->mapGetNode(in, "input", 0, nullptr);
        vi = vsapi->getVideoInfo(node);

        if (!vsh::isConstantVideoFormat(vi))
        {
            setError(out, "Invalid input clip, only constant format and dimensions input supported");
            return 1;
        }
        if (vi->format.sampleType != stInteger || (vi->format.bytesPerSample != 1 && vi->format.bytesPerSample != 2))
        {
            setError(out, "Invalid input clip, only 8-16 bit int formats supported");
            return 1;
        }
        if (vi->format.subSamplingH || vi->format.subSamplingW)
        {
            setError(out, "sub-sampled format is not supported, convert it to YUV444 or RGB first");
            return 1;
        }

        m = vsapi->mapNumElements(in, "sigma");
        if (m > 0)
        {
            for (i = 0; i < m; i++)
            {
                sigma.push_back(vsapi->mapGetFloat(in, "sigma", i, nullptr));

                if (sigma[i] < 0)
                {
                    setError(out, "Invalid \"sigma\" assigned, must be non-negative float number");
                    return 1;
                }
            }
        }
        else
        {
            sigma = MSRDefault.sigma;
        }

        size_t s, scount = sigma.size();

        for (s = 0; s < scount; s++)
        {
            if (sigma[s] > 0) break;
        }
        if (s >= scount)
        {
            for (i = 0; i < VSMaxPlaneCount; i++)
                process[i] = 0;
        }

        lower_thr = vsapi->mapGetFloat(in, "lower_thr", 0, &error);
        if (error)
            lower_thr = MSRDefault.lower_thr;
        if (lower_thr < 0)
        {
            setError(out, "Invalid \"lower_thr\" assigned, must be float number ranges in [0, 1)");
            return 1;
        }

        upper_thr = vsapi->mapGetFloat(in, "upper_thr", 0, &error);
        if (error)
            upper_thr = MSRDefault.upper_thr;
        if (upper_thr < 0)
        {
            setError(out, "Invalid \"upper_thr\" assigned, must be float number ranges in [0, 1)");
            return 1;
        }

        if (lower_thr + upper_thr >= 1)
        {
            setError(out, "Invalid \"lower_thr\" and \"upper_thr\" assigned, the sum of which mustn't equal or exceed 1");
            return 1;
        }

        fulls = vsapi->mapGetInt(in, "fulls", 0, &error) == 0 ? false : true;
        if (error)
            fulls_select();

        fulld = vsapi->mapGetInt(in, "fulld", 0, &error) == 0 ? false : true;
        if (error)
            fulld = fulls;

        int opt = vsh::int64ToIntS(vsapi->mapGetInt(in, "opt", 0, &error));
        if (error)
            opt = -1;
        retinex::Isa isa;
        if (!retinex::selectIsa(opt, &isa))
        {
            setError(out, "Invalid \"opt\" assigned, this CPU or build lacks the instruction set (-1 auto, 0 C, 1 SSE2, 2 AVX2, 3 NEON)");
            return 1;
        }
        kernels = retinex::getKernels(isa);

        return 0;
    }
};


////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////


// Linear map of the simplest color balance; copy means the filtered plane is flat and the source is used unchanged.
// Without clipping Floor and Ceil are -FLType_MAX and FLType_MAX, which leaves every finite value as it is.
struct ColorBalance
{
    bool copy = false;
    FLType gain = 1, offset = 0, Floor = -FLType_MAX, Ceil = FLType_MAX;

    FLType apply(FLType x) const
    {
        return Clip(x * gain + offset, Floor, Ceil);
    }
};


class MSRProcess
    : public VSProcess
{
private:
    const MSRData &d;

private:
    template < typename T >
    void process_core();

protected:
    virtual void process_core8() = 0;
    virtual void process_core16() = 0;

public:
    MSRProcess(const MSRData &_d, int n, VSFrameContext *frameCtx, VSCore *core, const VSAPI *_vsapi)
        : VSProcess(_d, n, frameCtx, core, _vsapi), d(_d) {}

    virtual ~MSRProcess() {}

    // Multi Scale Retinex process kernel for floating point data; minmax (if given) receives the minimum and maximum of odata
    int MSRKernel(FLType *odata, const FLType *idata, FLType *minmax = nullptr) const;

    // Simplest color balance with pixel clipping on either side of the dynamic range: the linear map from odata to [Floor, Ceil]
    bool ColorBalanceParams(const FLType *odata, FLType min, FLType max, FLType Floor, FLType Ceil, bool round, ColorBalance &cb) const;
    template < typename T >
    int SimplestColorBalance(T *dst, const FLType *odata, const T *src, T dFloor, T dCeil, FLType min, FLType max) const; // odata as input, dst as output, src as source
};


////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////


template < typename T >
int MSRProcess::SimplestColorBalance(T *dst, const FLType *odata, const T *src, T dFloor, T dCeil, FLType min, FLType max) const
{
    int i, j, upper;
    ColorBalance cb;

    if (!ColorBalanceParams(odata, min, max, static_cast<FLType>(dFloor), static_cast<FLType>(dCeil), true, cb))
    {
        memcpy(dst, src, sizeof(T)*pcount);
        return 1;
    }

    for (j = 0; j < height; j++)
    {
        i = stride * j;
        for (upper = i + width; i < upper; i++)
            dst[i] = static_cast<T>(cb.apply(odata[i]));
    }

    return 0;
}


////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////


#endif
