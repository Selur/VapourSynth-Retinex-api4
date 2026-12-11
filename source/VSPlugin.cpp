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


#include <VapourSynth4.h>
#include <VSHelper4.h>
#include "MSRCP.h"
#include "MSRCR.h"
#include "Version.h"


////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////


namespace {


class VsArgs
    : public Args
{
private:
    const VSMap *in;
    const VSAPI *vsapi;

public:
    VsArgs(const VSMap *_in, const VSAPI *_vsapi)
        : in(_in), vsapi(_vsapi) {}

    int num(const char *name) const override
    {
        int n = vsapi->mapNumElements(in, name);
        return n > 0 ? n : 0;
    }

    double f(const char *name, int index) const override { return vsapi->mapGetFloat(in, name, index, nullptr); }
    int i(const char *name) const override { return vsh::int64ToIntS(vsapi->mapGetInt(in, name, 0, nullptr)); }
    bool b(const char *name) const override { return vsapi->mapGetInt(in, name, 0, nullptr) != 0; }
};


template < typename Data >
struct VsFilter
{
    Data d;
    VSNode *node = nullptr;
    const VSVideoInfo *vi = nullptr;
};


template < typename Data, typename Process >
const VSFrame *VS_CC filterGetFrame(int n, int activationReason, void *instanceData, void **frameData, VSFrameContext *frameCtx, VSCore *core, const VSAPI *vsapi)
{
    const VsFilter<Data> *f = reinterpret_cast<const VsFilter<Data> *>(instanceData);

    if (activationReason == arInitial)
    {
        vsapi->requestFrameFilter(n, f->node, frameCtx);
    }
    else if (activationReason == arAllFramesReady)
    {
        const VSFrame *src = vsapi->getFrameFilter(n, f->node, frameCtx);
        if (!f->d.enabled)
            return src;

        const VSVideoFormat *fi = vsapi->getVideoFrameFormat(src);
        FrameIO io;
        io.width = vsapi->getFrameWidth(src, 0);
        io.height = vsapi->getFrameHeight(src, 0);
        io.stride = static_cast<int>(vsapi->getStride(src, 0) / fi->bytesPerSample);

        VSFrame *dst = vsapi->newVideoFrame(fi, io.width, io.height, src, core);
        for (int p = 0; p < fi->numPlanes; p++)
        {
            io.src[p] = vsapi->getReadPtr(src, p);
            io.dst[p] = vsapi->getWritePtr(dst, p);
        }

        Process(f->d, io).process();

        vsapi->freeFrame(src);
        return dst;
    }

    return nullptr;
}


template < typename Data >
void VS_CC filterFree(void *instanceData, VSCore *core, const VSAPI *vsapi)
{
    VsFilter<Data> *f = reinterpret_cast<VsFilter<Data> *>(instanceData);

    vsapi->freeNode(f->node);
    delete f;
}


template < typename Data, typename Process >
void VS_CC filterCreate(const VSMap *in, VSMap *out, void *userData, VSCore *core, const VSAPI *vsapi)
{
    VsFilter<Data> *f = new VsFilter<Data>();

    f->node = vsapi->mapGetNode(in, "input", 0, nullptr);
    f->vi = vsapi->getVideoInfo(f->node);

    const VSVideoFormat &vf = f->vi->format;
    ClipFormat fmt;
    fmt.constant = vsh::isConstantVideoFormat(f->vi) != 0;
    fmt.family = vf.colorFamily == cfRGB ? ColorFamily::RGB : vf.colorFamily == cfGray ? ColorFamily::Gray : ColorFamily::YUV;
    fmt.bits = vf.bitsPerSample;
    fmt.bytes = vf.bytesPerSample;
    fmt.integer = vf.sampleType == stInteger;
    fmt.subsampled = vf.subSamplingW || vf.subSamplingH;

    std::string error = f->d.init(VsArgs(in, vsapi), fmt);
    if (!error.empty())
    {
        vsapi->mapSetError(out, ("retinex." + f->d.name() + ": " + error).c_str());
        vsapi->freeNode(f->node);
        delete f;
        return;
    }

    VSFilterDependency deps[] = { { f->node, rpStrictSpatial } };
    vsapi->createVideoFilter(out, f->d.name().c_str(), f->vi, filterGetFrame<Data, Process>, filterFree<Data>, fmParallel, deps, 1, f, core);
}


}


////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////


VS_EXTERNAL_API(void) VapourSynthPluginInit2(VSPlugin *plugin, const VSPLUGINAPI *vspapi)
{
    vspapi->configPlugin("com.vapoursynth.retinex", "retinex",
        "Implementation of Retinex algorithm for VapourSynth.",
        VS_MAKE_VERSION(RETINEX_VERSION_MAJOR, RETINEX_VERSION_MINOR), VAPOURSYNTH_API_VERSION, 0, plugin);

    vspapi->registerFunction("MSRCP", "input:vnode;sigma:float[]:opt;lower_thr:float:opt;upper_thr:float:opt;fulls:int:opt;fulld:int:opt;chroma_protect:float:opt;opt:int:opt", "clip:vnode", filterCreate<MSRCPData, MSRCPProcess>, nullptr, plugin);
    vspapi->registerFunction("MSRCR", "input:vnode;sigma:float[]:opt;lower_thr:float:opt;upper_thr:float:opt;fulls:int:opt;fulld:int:opt;restore:float:opt;opt:int:opt", "clip:vnode", filterCreate<MSRCRData, MSRCRProcess>, nullptr, plugin);
}


////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
