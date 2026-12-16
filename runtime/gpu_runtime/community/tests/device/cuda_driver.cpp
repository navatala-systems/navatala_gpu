// SPDX-License-Identifier: Apache-2.0
#include "driver.hpp"
#include <cuda.h>
#include <cstdlib>

namespace TestDriver
{
bool finished = false;
unsigned launches = 0, replays = 0;
static Kernel kernel;
static CUcontext current;
template<class T> CUresult handle(T* out) { *out = reinterpret_cast<T>(&kernel); return CUDA_SUCCESS; }
}
using namespace TestDriver;

CUresult cuInit(unsigned) { return CUDA_SUCCESS; }
CUresult cuDeviceGet(CUdevice* out, int i) { *out = i; return CUDA_SUCCESS; }
CUresult cuDeviceGetUuid(CUuuid* out, CUdevice) { std::memset(out, 42, sizeof(*out)); return CUDA_SUCCESS; }
CUresult cuDriverGetVersion(int* out) { *out = 13000; return CUDA_SUCCESS; }
CUresult cuDeviceGetAttribute(int* out, CUdevice_attribute attr, CUdevice)
{
    *out = attr == CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR ? 8 :
        attr == CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR ? 6 : 1024;
    return CUDA_SUCCESS;
}
#if CUDA_VERSION >= 13000
CUresult cuCtxCreate(CUcontext* out, CUctxCreateParams*, unsigned, CUdevice)
#else
CUresult cuCtxCreate(CUcontext* out, unsigned, CUdevice)
#endif
{
    handle(out);
    current = *out;
    return CUDA_SUCCESS;
}
CUresult cuCtxDestroy(CUcontext) { return CUDA_SUCCESS; }
CUresult cuCtxPushCurrent(CUcontext c) { current = c; return CUDA_SUCCESS; }
CUresult cuCtxPopCurrent(CUcontext* out) { *out = current; current = nullptr; return CUDA_SUCCESS; }
CUresult cuDevicePrimaryCtxRetain(CUcontext*, CUdevice) { return CUDA_ERROR_NOT_SUPPORTED; }
CUresult cuDevicePrimaryCtxRelease(CUdevice) { return CUDA_ERROR_NOT_SUPPORTED; }
CUresult cuModuleLoadData(CUmodule* out, const void*) { return handle(out); }
CUresult cuModuleUnload(CUmodule) { return CUDA_SUCCESS; }
CUresult cuModuleGetFunction(CUfunction* out, CUmodule, const char*) { return handle(out); }
CUresult cuFuncGetAttribute(int* out, CUfunction_attribute attr, CUfunction)
{
    *out = attr == CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK ? 512 : 0;
    return CUDA_SUCCESS;
}
CUresult cuStreamCreate(CUstream* out, unsigned) { return handle(out); }
CUresult cuStreamQuery(CUstream) { return finished ? CUDA_SUCCESS : CUDA_ERROR_NOT_READY; }
CUresult cuStreamDestroy(CUstream) { return CUDA_SUCCESS; }
CUresult cuMemGetInfo(size_t*, size_t*) { return CUDA_ERROR_NOT_SUPPORTED; }
CUresult cuMemAlloc(CUdeviceptr* out, size_t n)
{
    *out = reinterpret_cast<CUdeviceptr>(std::malloc(n));
    return *out ? CUDA_SUCCESS : CUDA_ERROR_OUT_OF_MEMORY;
}
CUresult cuMemFree(CUdeviceptr p) { std::free(reinterpret_cast<void*>(p)); return CUDA_SUCCESS; }
CUresult cuMemHostAlloc(void** out, size_t n, unsigned) { *out = std::malloc(n); return CUDA_SUCCESS; }
CUresult cuMemFreeHost(void* p) { std::free(p); return CUDA_SUCCESS; }
CUresult cuMemsetD8Async(CUdeviceptr dst, unsigned char c, size_t n, CUstream)
{ std::memset(reinterpret_cast<void*>(dst), c, n); return CUDA_SUCCESS; }
CUresult cuMemcpyHtoDAsync(CUdeviceptr dst, const void* src, size_t n, CUstream)
{ std::memcpy(reinterpret_cast<void*>(dst), src, n); return CUDA_SUCCESS; }
CUresult cuMemcpyDtoHAsync(void* dst, CUdeviceptr src, size_t n, CUstream)
{ std::memcpy(dst, reinterpret_cast<void*>(src), n); return CUDA_SUCCESS; }
CUresult cuMemcpyDtoDAsync(CUdeviceptr dst, CUdeviceptr src, size_t n, CUstream stream)
{ return cuMemcpyHtoDAsync(dst, reinterpret_cast<void*>(src), n, stream); }
CUresult cuLaunchKernel(CUfunction, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned,
                        unsigned, CUstream, void** args, void**)
{
    Kernel action;
    action.bind(args);
    action.execute();
    ++launches;
    return CUDA_SUCCESS;
}
CUresult cuGraphCreate(CUgraph* out, unsigned) { return handle(out); }
CUresult cuGraphInstantiate(CUgraphExec* out, CUgraph, unsigned long long) { return handle(out); }
CUresult cuGraphAddKernelNode(CUgraphNode* out, CUgraph, const CUgraphNode*, size_t, const CUDA_KERNEL_NODE_PARAMS* p)
{ kernel.bind(p->kernelParams); return handle(out); }
CUresult cuGraphExecKernelNodeSetParams(CUgraphExec, CUgraphNode, const CUDA_KERNEL_NODE_PARAMS* p)
{ kernel.bind(p->kernelParams); return CUDA_SUCCESS; }
CUresult cuGraphLaunch(CUgraphExec, CUstream) { kernel.execute(); ++replays; return CUDA_SUCCESS; }
CUresult cuGraphDestroy(CUgraph) { return CUDA_SUCCESS; }
CUresult cuGraphExecDestroy(CUgraphExec) { return CUDA_SUCCESS; }
CUresult cuGraphAddEmptyNode(CUgraphNode*, CUgraph, const CUgraphNode*, size_t) { return CUDA_ERROR_NOT_SUPPORTED; }
CUresult cuGraphAddMemcpyNode(CUgraphNode*, CUgraph, const CUgraphNode*, size_t, const CUDA_MEMCPY3D*, CUcontext)
{ return CUDA_ERROR_NOT_SUPPORTED; }
CUresult cuGraphAddMemsetNode(CUgraphNode*, CUgraph, const CUgraphNode*, size_t, const CUDA_MEMSET_NODE_PARAMS*, CUcontext)
{ return CUDA_ERROR_NOT_SUPPORTED; }
CUresult cuGraphExecMemcpyNodeSetParams(CUgraphExec, CUgraphNode, const CUDA_MEMCPY3D*, CUcontext)
{ return CUDA_ERROR_NOT_SUPPORTED; }
CUresult cuGraphExecMemsetNodeSetParams(CUgraphExec, CUgraphNode, const CUDA_MEMSET_NODE_PARAMS*, CUcontext)
{ return CUDA_ERROR_NOT_SUPPORTED; }
