/*
* Retinex filter - AviSynth+ plugin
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


#include <cstring>
#include <avisynth.h>
#include "MSRCP.h"
#include "MSRCR.h"
#include "Version.h"


////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////


namespace {


// Argument lists of the earlier AviSynth port of this filter, plus opt.
const char *const kMSRCPSignature = "c[sigma]f*[lower_thr]f[upper_thr]f[fulls]b[fulld]b[chroma_protect]f[opt]i";
const char *const kMSRCRSignature = "c[sigma]f*[lower_thr]f[upper_thr]f[fulls]b[fulld]b[restore]f[opt]i";


// Named access to the positional AVSValue array, indexed by the signature.
class AvsArgs
    : public Args
{
private:
    const AVSValue &a;
    const char *sig;

    int index(const char *name) const
    {
        int k = 0;
        for (const char *c = sig; *c; k++)
        {
            if (*c == '[')
            {
                const char *e = std::strchr(c, ']');
                if (size_t(e - c - 1) == std::strlen(name) && std::strncmp(c + 1, name, size_t(e - c - 1)) == 0)
                    return k;
                c = e + 2;
            }
            else
            {
                c++;
            }
            if (*c == '*' || *c == '+')
                c++;
        }
        return -1;
    }

    const AVSValue &value(const char *name) const { return a[index(name)]; }

public:
    AvsArgs(const AVSValue &_a, const char *_sig)
        : a(_a), sig(_sig) {}

    int num(const char *name) const override
    {
        if (index(name) < 0 || !value(name).Defined())
            return 0;
        return value(name).IsArray() ? value(name).ArraySize() : 1;
    }

    double f(const char *name, int index) const override
    {
        const AVSValue &v = value(name);
        return v.IsArray() ? v[index].AsFloat() : v.AsFloat();
    }

    int i(const char *name) const override { return value(name).AsInt(); }
    bool b(const char *name) const override { return value(name).AsBool(); }
};


template < typename Data, typename Process >
class RetinexAvs
    : public GenericVideoFilter
{
private:
    Data d;
    int planes[MaxPlaneCount];
    int plane_count;
    bool alpha;
    bool has_v8;

    static bool samePitch(const PVideoFrame &a, const PVideoFrame &b, const int *planes, int count, int pitch)
    {
        for (int p = 0; p < count; p++)
        {
            if (a->GetPitch(planes[p]) != pitch || b->GetPitch(planes[p]) != pitch)
                return false;
        }
        return true;
    }

public:
    RetinexAvs(PClip _child, const AVSValue &args, const char *sig, IScriptEnvironment *env)
        : GenericVideoFilter(_child)
    {
        const char *name = d.name().c_str();
        ClipFormat fmt;

        if (vi.IsY())
        {
            fmt.family = ColorFamily::Gray;
            planes[0] = PLANAR_Y;
            plane_count = 1;
        }
        else if (vi.IsPlanarRGB() || vi.IsPlanarRGBA())
        {
            fmt.family = ColorFamily::RGB;
            planes[0] = PLANAR_R;
            planes[1] = PLANAR_G;
            planes[2] = PLANAR_B;
            plane_count = 3;
        }
        else if (vi.IsPlanar() && (vi.IsYUV() || vi.IsYUVA()))
        {
            fmt.family = ColorFamily::YUV;
            fmt.subsampled = !vi.Is444();
            planes[0] = PLANAR_Y;
            planes[1] = PLANAR_U;
            planes[2] = PLANAR_V;
            plane_count = 3;
        }
        else
        {
            env->ThrowError("%s: only planar Y, YUV and RGB input supported, convert packed formats with ConvertToPlanarRGB() or ConvertToYUV444()", name);
        }

        alpha = vi.IsYUVA() || vi.IsPlanarRGBA();
        fmt.bits = vi.BitsPerComponent();
        fmt.bytes = vi.ComponentSize();
        fmt.integer = fmt.bits <= 16;

        std::string error = d.init(AvsArgs(args, sig), fmt);
        if (!error.empty())
            env->ThrowError("%s: %s", name, error.c_str());

        try
        {
            env->CheckVersion(8);
            has_v8 = true;
        }
        catch (const AvisynthError &)
        {
            has_v8 = false;
        }
    }

    PVideoFrame __stdcall GetFrame(int n, IScriptEnvironment *env) override
    {
        PVideoFrame src = child->GetFrame(n, env);
        if (!d.enabled)
            return src;

        PVideoFrame dst = has_v8 ? env->NewVideoFrameP(vi, &src) : env->NewVideoFrame(vi);
        const int pitch = dst->GetPitch(planes[0]);

        // The filter addresses source and destination with one stride: copy a source with other pitches first.
        if (!samePitch(src, dst, planes, plane_count, pitch))
        {
            PVideoFrame tmp = env->NewVideoFrame(vi);
            for (int p = 0; p < plane_count; p++)
                env->BitBlt(tmp->GetWritePtr(planes[p]), tmp->GetPitch(planes[p]), src->GetReadPtr(planes[p]), src->GetPitch(planes[p]),
                    src->GetRowSize(planes[p]), src->GetHeight(planes[p]));
            if (!samePitch(tmp, dst, planes, plane_count, pitch))
                env->ThrowError("%s: the planes of a new frame have different pitches", d.name().c_str());
            if (alpha)
                env->BitBlt(dst->GetWritePtr(PLANAR_A), dst->GetPitch(PLANAR_A), src->GetReadPtr(PLANAR_A), src->GetPitch(PLANAR_A),
                    src->GetRowSize(PLANAR_A), src->GetHeight(PLANAR_A));
            src = tmp;
        }
        else if (alpha)
        {
            env->BitBlt(dst->GetWritePtr(PLANAR_A), dst->GetPitch(PLANAR_A), src->GetReadPtr(PLANAR_A), src->GetPitch(PLANAR_A),
                src->GetRowSize(PLANAR_A), src->GetHeight(PLANAR_A));
        }

        FrameIO io;
        io.width = vi.width;
        io.height = vi.height;
        io.stride = pitch / vi.ComponentSize();
        for (int p = 0; p < plane_count; p++)
        {
            io.src[p] = src->GetReadPtr(planes[p]);
            io.dst[p] = dst->GetWritePtr(planes[p]);
        }

        Process(d, io).process();

        return dst;
    }

    int __stdcall SetCacheHints(int cachehints, int frame_range) override
    {
        return cachehints == CACHE_GET_MTMODE ? MT_NICE_FILTER : 0;
    }
};


template < typename Data, typename Process >
AVSValue __cdecl filterCreate(AVSValue args, void *user_data, IScriptEnvironment *env)
{
    return new RetinexAvs<Data, Process>(args[0].AsClip(), args, static_cast<const char *>(user_data), env);
}


}


////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////


#ifdef _WIN32
#define RETINEX_AVS_EXPORT extern "C" __declspec(dllexport)
#else
#define RETINEX_AVS_EXPORT extern "C" __attribute__((visibility("default")))
#endif

const AVS_Linkage *AVS_linkage = nullptr;

RETINEX_AVS_EXPORT const char *__stdcall AvisynthPluginInit3(IScriptEnvironment *env, const AVS_Linkage *const vectors)
{
    AVS_linkage = vectors;

    env->AddFunction("MSRCP", kMSRCPSignature, filterCreate<MSRCPData, MSRCPProcess>, const_cast<char *>(kMSRCPSignature));
    env->AddFunction("MSRCR", kMSRCRSignature, filterCreate<MSRCRData, MSRCRProcess>, const_cast<char *>(kMSRCRSignature));

    return "Retinex " RETINEX_VERSION;
}


////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
