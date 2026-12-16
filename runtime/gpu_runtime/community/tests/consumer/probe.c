// SPDX-License-Identifier: Apache-2.0
#include <navatala_gpu/exec.h>
#if NAVATALA_GPU_EXEC_ABI_VERSION != 15
#error "Expected execution ABI 15"
#endif
int probe(void)
{
    NavatalaGpuExecLifetime invalid = {0, 0, 0};
    NavatalaGpuExecId id = 999;
    NavatalaGpuExecCommunityAuthority authority = {0};
    authority.manifest_sha256 = (NavatalaGpuExecText){0};
#if NAVATALA_GPU_COMMUNITY_CUDA
    NavatalaErrorCode status = navatala_gpu_exec_programs_admit(0, NULL, &authority, &id);
#else
    NavatalaErrorCode status = navatala_gpu_exec_programs_admit_hip(0, NULL, &authority,
        NULL, 0, NULL, 0, NULL, 0, &id);
#endif
    return status != NAVATALA_INVALID_PARAM || id != 999 ||
           navatala_gpu_exec_context_release(invalid) == NAVATALA_SUCCESS;
}
