// SPDX-License-Identifier: Apache-2.0
#ifndef NAVATALA_GPU_EXEC_STATUS_H
#define NAVATALA_GPU_EXEC_STATUS_H

/* When the classic runtime is installed, use its existing definition in
 * either include order. Standalone builds use the identical ABI 6 enum,
 * checked against the classic header by the source inventory. */
#if __has_include(<navatala/navatala_ffi.h>)
#include <navatala/navatala_ffi.h>
#else
typedef enum NavatalaErrorCode {
    NAVATALA_SUCCESS           = 0,
    NAVATALA_INVALID_HANDLE    = 1,
    NAVATALA_INVALID_PARAM     = 2,
    NAVATALA_GPU_ERROR         = 3,
    NAVATALA_OUT_OF_MEMORY     = 4,
    NAVATALA_NOT_IMPLEMENTED   = 5,
    NAVATALA_IO_ERROR          = 6,
    NAVATALA_RUNTIME_ERROR     = 7,
    NAVATALA_OVERFLOW_ERROR    = 8,
    NAVATALA_TIMEOUT           = 9,
    NAVATALA_CANCELLED         = 10,
    NAVATALA_NOT_FOUND         = 11,
    NAVATALA_ALREADY_EXISTS    = 12,
    NAVATALA_PERMISSION_DENIED = 13,
    NAVATALA_INTERNAL_ERROR    = 99
} NavatalaErrorCode;
#endif

#endif
