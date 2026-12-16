// SPDX-License-Identifier: Apache-2.0
#include "driver.hpp"
#include <hip/hip_runtime.h>
#include <cstdlib>

namespace TestDriver
{
bool finished = false;
unsigned launches = 0, replays = 0;
static Kernel kernel;
static int current;
template<class T> hipError_t handle(T* out) { *out = reinterpret_cast<T>(&kernel); return hipSuccess; }
}
using namespace TestDriver;

hipError_t hipGetDeviceCount(int* out) { *out = 1; return hipSuccess; }
#if defined(COMMUNITY_HIP_INLINE_PROPERTIES)
// Match HipOwner::probe and the entry point called by the inline wrapper.
hipError_t hipGetDevicePropertiesR0600(hipDeviceProp_t* p, int)
#else
hipError_t hipGetDeviceProperties(hipDeviceProp_t* p, int)
#endif
{
    *p = {};
    std::strcpy(p->gcnArchName, "gfx1030");
    p->warpSize = 32;
    return hipSuccess;
}
hipError_t hipDriverGetVersion(int* out) { *out = 70200000; return hipSuccess; }
hipError_t hipDeviceGetUuid(hipUUID* out, hipDevice_t) { std::memset(out, 42, sizeof(*out)); return hipSuccess; }
hipError_t hipDeviceGetPCIBusId(char*, int, int) { return hipErrorNotSupported; }
hipError_t hipDeviceGetAttribute(int* out, hipDeviceAttribute_t, int) { *out = 1024; return hipSuccess; }
hipError_t hipGetDevice(int* out) { *out = current; return hipSuccess; }
hipError_t hipSetDevice(int i) { current = i; return hipSuccess; }
hipError_t hipDeviceSynchronize() { return hipSuccess; }
hipError_t hipModuleLoadData(hipModule_t* out, const void*) { return handle(out); }
hipError_t hipModuleGetFunction(hipFunction_t* out, hipModule_t, const char*) { return handle(out); }
hipError_t hipFuncGetAttribute(int* out, hipFunction_attribute attr, hipFunction_t)
{
    *out = attr == HIP_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK ? 512 : 0;
    return hipSuccess;
}
hipError_t hipModuleUnload(hipModule_t) { return hipSuccess; }
hipError_t hipStreamCreateWithFlags(hipStream_t* out, unsigned) { return handle(out); }
hipError_t hipStreamDestroy(hipStream_t) { return hipSuccess; }
hipError_t hipStreamQuery(hipStream_t) { return finished ? hipSuccess : hipErrorNotReady; }
hipError_t hipEventCreateWithFlags(hipEvent_t* out, unsigned) { return handle(out); }
hipError_t hipEventRecord(hipEvent_t, hipStream_t) { return hipSuccess; }
hipError_t hipEventQuery(hipEvent_t) { return finished ? hipSuccess : hipErrorNotReady; }
hipError_t hipEventDestroy(hipEvent_t) { return hipSuccess; }
hipError_t hipMalloc(void** out, size_t n) { *out = std::malloc(n); return *out ? hipSuccess : hipErrorOutOfMemory; }
hipError_t hipFree(void* p) { std::free(p); return hipSuccess; }
hipError_t hipHostMalloc(void** out, size_t n, unsigned) { return hipMalloc(out, n); }
hipError_t hipHostFree(void* p) { return hipFree(p); }
hipError_t hipMemsetD8Async(hipDeviceptr_t dst, unsigned char c, size_t n, hipStream_t)
{ std::memset(dst, c, n); return hipSuccess; }
hipError_t hipMemcpyHtoDAsync(hipDeviceptr_t dst, const void* src, size_t n, hipStream_t)
{ std::memcpy(dst, src, n); return hipSuccess; }
hipError_t hipMemcpyDtoHAsync(void* dst, hipDeviceptr_t src, size_t n, hipStream_t)
{ std::memcpy(dst, src, n); return hipSuccess; }
hipError_t hipMemcpyDtoDAsync(hipDeviceptr_t dst, hipDeviceptr_t src, size_t n, hipStream_t)
{ std::memcpy(dst, src, n); return hipSuccess; }
hipError_t hipModuleLaunchKernel(hipFunction_t, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned,
                                 unsigned, hipStream_t, void** args, void**)
{
    Kernel action;
    action.bind(args);
    action.execute();
    ++launches;
    return hipSuccess;
}
hipError_t hipGraphCreate(hipGraph_t* out, unsigned) { return handle(out); }
hipError_t hipGraphInstantiate(hipGraphExec_t* out, hipGraph_t, hipGraphNode_t*, char*, size_t) { return handle(out); }
hipError_t hipGraphAddKernelNode(hipGraphNode_t* out, hipGraph_t, const hipGraphNode_t*, size_t,
                                const hipKernelNodeParams* p)
{ kernel.bind(p->kernelParams); return handle(out); }
hipError_t hipGraphExecKernelNodeSetParams(hipGraphExec_t, hipGraphNode_t, const hipKernelNodeParams* p)
{ kernel.bind(p->kernelParams); return hipSuccess; }
hipError_t hipGraphLaunch(hipGraphExec_t, hipStream_t) { kernel.execute(); ++replays; return hipSuccess; }
hipError_t hipGraphDestroy(hipGraph_t) { return hipSuccess; }
hipError_t hipGraphExecDestroy(hipGraphExec_t) { return hipSuccess; }
hipError_t hipGraphAddEmptyNode(hipGraphNode_t*, hipGraph_t, const hipGraphNode_t*, size_t)
{ return hipErrorNotSupported; }
hipError_t hipGraphAddMemcpyNode1D(hipGraphNode_t*, hipGraph_t, const hipGraphNode_t*, size_t, void*, const void*,
                                  size_t, hipMemcpyKind)
{ return hipErrorNotSupported; }
hipError_t hipGraphAddMemsetNode(hipGraphNode_t*, hipGraph_t, const hipGraphNode_t*, size_t, const hipMemsetParams*)
{ return hipErrorNotSupported; }
hipError_t hipGraphExecMemcpyNodeSetParams1D(hipGraphExec_t, hipGraphNode_t, void*, const void*, size_t, hipMemcpyKind)
{ return hipErrorNotSupported; }
hipError_t hipGraphExecMemsetNodeSetParams(hipGraphExec_t, hipGraphNode_t, const hipMemsetParams*)
{ return hipErrorNotSupported; }
