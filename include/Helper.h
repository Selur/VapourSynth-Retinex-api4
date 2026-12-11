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


#ifndef HELPER_H_
#define HELPER_H_


#include <string>
#include <vector>
#include <cmath>
#include <cfloat>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <utility>
#include <cstdlib>
#ifdef _WIN32
#include <malloc.h>
#endif


////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////


#include "Kernels.h"


const FLType FLType_MAX = sizeof(FLType) < 8 ? FLT_MAX : DBL_MAX;
const FLType FLType_MIN = sizeof(FLType) < 8 ? FLT_MIN : DBL_MIN;


template < typename T >
T Min(T a, T b)
{
    return b < a ? b : a;
}

template < typename T >
T Max(T a, T b)
{
    return b > a ? b : a;
}

template < typename T >
T Clip(T input, T Floor, T Ceil)
{
    return input <= Floor ? Floor : input >= Ceil ? Ceil : input;
}

template <typename T>
inline T Abs(T input)
{
    return input < 0 ? -input : input;
}

template <typename T>
inline T Round_Div(T dividend, T divisor)
{
    return (dividend + divisor / 2) / divisor;
}


////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////


const size_t Alignment = 32;


template < typename T >
T * vs_aligned_malloc(size_t size, size_t alignment)
{
#ifdef _WIN32
    return static_cast<T *>(_aligned_malloc(size, alignment));
#else
    void *p = nullptr;
    return posix_memalign(&p, alignment, size) == 0 ? static_cast<T *>(p) : nullptr;
#endif
}

inline void vs_aligned_free(void * ptr)
{
#ifdef _WIN32
    _aligned_free(ptr);
#else
    free(ptr);
#endif
}


// Keeps floating point planes for reuse by later frames, so they are not allocated and faulted in again per frame.
class PlanePool
{
private:
    std::mutex mutex;
    std::vector<std::pair<FLType *, size_t>> buffers;

public:
    PlanePool() {}
    PlanePool(const PlanePool &) = delete;
    PlanePool &operator=(const PlanePool &) = delete;

    ~PlanePool()
    {
        for (auto &b : buffers)
            vs_aligned_free(b.first);
    }

    FLType *get(size_t count)
    {
        {
            std::lock_guard<std::mutex> lock(mutex);
            for (size_t i = 0; i < buffers.size(); i++)
            {
                if (buffers[i].second == count)
                {
                    FLType *p = buffers[i].first;
                    buffers[i] = buffers.back();
                    buffers.pop_back();
                    return p;
                }
            }
        }
        return vs_aligned_malloc<FLType>(sizeof(FLType) * count, Alignment);
    }

    void put(FLType *p, size_t count)
    {
        std::lock_guard<std::mutex> lock(mutex);
        buffers.emplace_back(p, count);
    }
};


template < typename T >
int stride_cal(int width)
{
    size_t Alignment2 = Alignment / sizeof(T);
    return static_cast<int>(width % Alignment2 == 0 ? width : (width / Alignment2 + 1) * Alignment2);
}


template < typename T >
void data2buff(T * dst, const T * src, int xoffset, int yoffset,
    int bufheight, int bufwidth, int bufstride, int height, int width, int stride)
{
    int x, y;
    T *dstp;
    const T *srcp;

    for (y = 0; y < height; y++)
    {
        dstp = dst + (yoffset + y) * bufstride;
        srcp = src + y * stride;
        for (x = 0; x < xoffset; x++)
            dstp[x] = srcp[0];
        memcpy(dstp + xoffset, srcp, sizeof(T)*width);
        for (x = xoffset + width; x < bufwidth; x++)
            dstp[x] = srcp[width - 1];
    }

    srcp = dst + yoffset * bufstride;
    for (y = 0; y < yoffset; y++)
    {
        dstp = dst + y * bufstride;
        memcpy(dstp, srcp, sizeof(T)*bufwidth);
    }

    srcp = dst + (yoffset + height - 1) * bufstride;
    for (y = yoffset + height; y < bufheight; y++)
    {
        dstp = dst + y * bufstride;
        memcpy(dstp, srcp, sizeof(T)*bufwidth);
    }
}

template < typename T >
T * newbuff(const T * src, int xoffset, int yoffset,
    int bufheight, int bufwidth, int bufstride, int height, int width, int stride)
{
    T * dst = vs_aligned_malloc<T>(sizeof(T)*bufheight*bufstride, Alignment);
    data2buff(dst, src, xoffset, yoffset, bufheight, bufwidth, bufstride, height, width, stride);
    return dst;
}

template < typename T >
void freebuff(T * buff)
{
    vs_aligned_free(buff);
}


////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////


const int MaxPlaneCount = 3;


enum class ColorFamily { Gray, RGB, YUV };


// Format of the input clip as the host reports it.
struct ClipFormat
{
    ColorFamily family = ColorFamily::Gray;
    int bits = 8;
    int bytes = 1;
    bool integer = true;
    bool subsampled = false;
    bool constant = true;
};


// Named access to the filter arguments of either host; num gives the element count, 0 if the argument is not set.
class Args
{
public:
    virtual ~Args() {}
    virtual int num(const char *name) const = 0;
    virtual double f(const char *name, int index = 0) const = 0;
    virtual int i(const char *name) const = 0;
    virtual bool b(const char *name) const = 0;
};


class FilterData
{
protected:
    std::string FunctionName = "";

public:
    ClipFormat format;

    // False if the filter leaves the clip unchanged, then the host returns the source frame.
    bool enabled = true;

public:
    FilterData(std::string _FunctionName = "")
        : FunctionName(_FunctionName) {}

    virtual ~FilterData() {}

    const std::string &name() const { return FunctionName; }

    // Reads and checks the arguments; returns the error message, empty on success.
    virtual std::string init(const Args &args, const ClipFormat &fmt) = 0;
};


////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////


// One frame as the host hands it over: R, G, B or Y, U, V planes, all with the same stride (in samples) in src and dst.
struct FrameIO
{
    const void *src[MaxPlaneCount] = {};
    void *dst[MaxPlaneCount] = {};
    int width = 0;
    int height = 0;
    int stride = 0;
};


class FrameProcess
{
protected:
    ColorFamily family;
    int Bps;
    int bps;

    int height;
    int width;
    int stride;
    int pcount;

    const void *srcp[MaxPlaneCount];
    void *dstp[MaxPlaneCount];

protected:
    virtual void process_core8() = 0;
    virtual void process_core16() = 0;

public:
    FrameProcess(const FilterData &d, const FrameIO &io)
        : family(d.format.family), Bps(d.format.bytes), bps(d.format.bits),
        height(io.height), width(io.width), stride(io.stride), pcount(io.stride * io.height)
    {
        for (int i = 0; i < MaxPlaneCount; i++)
        {
            srcp[i] = io.src[i];
            dstp[i] = io.dst[i];
        }
    }

    virtual ~FrameProcess() {}

    void process()
    {
        if (Bps == 1)
            process_core8();
        else if (Bps == 2)
            process_core16();
    }
};


////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////


#endif