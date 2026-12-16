// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Navatala Systems (OPC) Pvt Ltd
#pragma once

// Host-only seam for the isolated adapter test. The vendor SDK is not linked.
using hipStream_t = void*;
struct hipDeviceProp_t { char gcnArchName[256]; };
enum hipError_t { hipSuccess, hipErrorInvalidDevice };
hipError_t hipGetDevice(int*);
hipError_t hipGetDeviceProperties(hipDeviceProp_t*, int);
