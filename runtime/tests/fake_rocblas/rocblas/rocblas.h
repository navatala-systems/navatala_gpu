// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Navatala Systems (OPC) Pvt Ltd
#pragma once
#include <hip/hip_runtime.h>
#include <cstdint>

using rocblas_int = std::int32_t;
using rocblas_stride = std::int64_t;
struct FakeHandle;
using rocblas_handle = FakeHandle*;
enum rocblas_status {
    rocblas_status_success = 0, rocblas_status_not_implemented = 2,
    rocblas_status_invalid_pointer = 3, rocblas_status_internal_error = 6,
    rocblas_status_arch_mismatch = 15
};
enum rocblas_pointer_mode { rocblas_pointer_mode_host, rocblas_pointer_mode_device };
enum rocblas_operation {
    rocblas_operation_none, rocblas_operation_transpose, rocblas_operation_conjugate_transpose
};
enum rocblas_datatype { rocblas_datatype_f16_r, rocblas_datatype_f32_r };
enum rocblas_gemm_algo { rocblas_gemm_algo_standard };

rocblas_status rocblas_create_handle(rocblas_handle*);
rocblas_status rocblas_destroy_handle(rocblas_handle);
rocblas_status rocblas_set_pointer_mode(rocblas_handle, rocblas_pointer_mode);
rocblas_status rocblas_set_stream(rocblas_handle, hipStream_t);

rocblas_status rocblas_sgemm(rocblas_handle, rocblas_operation, rocblas_operation,
    rocblas_int, rocblas_int, rocblas_int, const float*, const float*, rocblas_int,
    const float*, rocblas_int, const float*, float*, rocblas_int);
rocblas_status rocblas_dgemm(rocblas_handle, rocblas_operation, rocblas_operation,
    rocblas_int, rocblas_int, rocblas_int, const double*, const double*, rocblas_int,
    const double*, rocblas_int, const double*, double*, rocblas_int);
rocblas_status rocblas_gemm_ex(rocblas_handle, rocblas_operation, rocblas_operation,
    rocblas_int, rocblas_int, rocblas_int, const void*,
    const void*, rocblas_datatype, rocblas_int, const void*, rocblas_datatype, rocblas_int,
    const void*, const void*, rocblas_datatype, rocblas_int, void*, rocblas_datatype, rocblas_int,
    rocblas_datatype, rocblas_gemm_algo, std::int32_t, std::uint32_t);
rocblas_status rocblas_gemm_strided_batched_ex(rocblas_handle, rocblas_operation, rocblas_operation,
    rocblas_int, rocblas_int, rocblas_int, const void*,
    const void*, rocblas_datatype, rocblas_int, rocblas_stride,
    const void*, rocblas_datatype, rocblas_int, rocblas_stride, const void*,
    const void*, rocblas_datatype, rocblas_int, rocblas_stride,
    void*, rocblas_datatype, rocblas_int, rocblas_stride, rocblas_int,
    rocblas_datatype, rocblas_gemm_algo, std::int32_t, std::uint32_t);
