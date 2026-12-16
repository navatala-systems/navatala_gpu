// SPDX-License-Identifier: Apache-2.0
#ifndef NAVATALA_GPU_EXEC_H
#define NAVATALA_GPU_EXEC_H
#include <stddef.h>
#include <stdint.h>
#include "status.h"

#define NAVATALA_GPU_EXEC_ABI_VERSION 15
#ifdef __cplusplus
#define NAVATALA_GPU_EXEC_NOEXCEPT noexcept
#else
#define NAVATALA_GPU_EXEC_NOEXCEPT
#endif

/* Community launch and graph receipts carry exactly (1 | this bit).
 * Their authority is the verified package manifest SHA-256. */
#define NAVATALA_GPU_EXEC_COMMUNITY_RECEIPT_BIT UINT32_C(0x40000000)

#ifdef __cplusplus
extern "C" {
#endif

/* Community interface. IDs are process-local, typed internally and never
 * reused. No ID is a vendor pointer. Unsupported builds leave outputs intact.
 * Callers must supply valid host storage for every nonempty byte span. */
typedef uint64_t NavatalaGpuExecId;
typedef struct NavatalaGpuExecIdentity {
    char uuid[41];
    char architecture[32];
    int32_t driver_version;
} NavatalaGpuExecIdentity;
typedef struct NavatalaGpuExecLifetime {
    NavatalaGpuExecId context;
    uint64_t session;
    uint64_t epoch;
} NavatalaGpuExecLifetime;
typedef enum NavatalaGpuExecCompletion {
    NAVATALA_GPU_EXEC_PENDING = 0,
    NAVATALA_GPU_EXEC_COMPLETE = 1,
    NAVATALA_GPU_EXEC_FAILED = 2
} NavatalaGpuExecCompletion;

/* The trusted native embedder verifies the package directory and supplies
 * its manifest SHA-256, architecture and compile flags together with the
 * corresponding typed metadata. The runtime copies these descriptors and
 * checks each image against its digest before loading. This is a package
 * identity, not proof of origin. */
typedef struct NavatalaGpuExecText { const char* data; size_t size; } NavatalaGpuExecText;
typedef enum NavatalaGpuExecArtifactKind {
    NAVATALA_GPU_EXEC_CUBIN = 0,
    NAVATALA_GPU_EXEC_PTX = 1,
    NAVATALA_GPU_EXEC_SOURCE = 2,
    NAVATALA_GPU_EXEC_NVRTC = 3,
    NAVATALA_GPU_EXEC_HSACO = 4 /* bare AMDGPU ELF code object; never an offload bundle */
} NavatalaGpuExecArtifactKind;
typedef struct NavatalaGpuExecArgument {
    NavatalaGpuExecText name;
    uint64_t ordinal, role, access, memory_kind;
    uint32_t required;
    uint64_t minimum_bytes, maximum_bytes, alignment;
    NavatalaGpuExecText params_layout;
    uint64_t scalar_count, scalar_bytes;
} NavatalaGpuExecArgument;
typedef struct NavatalaGpuExecImage {
    NavatalaGpuExecText id;
    uint32_t kind;
    NavatalaGpuExecText sha256, architecture, entry, abi_sha256;
    const NavatalaGpuExecText* compile_flags;
    size_t compile_flag_count;
    NavatalaGpuExecText inspection_sha256, inspected_artifact_sha256;
    uint32_t ptx_absent;
    uint32_t abi_bound;
    const NavatalaGpuExecArgument* arguments;
    size_t argument_count;
} NavatalaGpuExecImage;
typedef struct NavatalaGpuExecManifest {
    NavatalaGpuExecText package_id, build_record_sha256, projection_sha256, profile;
    const NavatalaGpuExecImage* images;
    size_t image_count;
} NavatalaGpuExecManifest;
typedef struct NavatalaGpuExecCommunityAuthority {
    NavatalaGpuExecText manifest_sha256, architecture;
    const NavatalaGpuExecText* compile_flags;
    size_t compile_flag_count;
} NavatalaGpuExecCommunityAuthority;

typedef struct NavatalaGpuExecBinding {
    NavatalaGpuExecId buffer;
    size_t offset, bytes;
} NavatalaGpuExecBinding;
/* Additive typed transport. Scalars require a zero buffer binding; buffers
 * require value == 0. kind uses NAVATALA_GPU_EXEC_ARGUMENT_* above. */
typedef struct NavatalaGpuExecValueBinding {
    NavatalaGpuExecBinding binding;
    uint32_t kind;
    uint64_t value; /* For F64, the exact IEEE 754 binary64 bits. */
} NavatalaGpuExecValueBinding;
typedef struct NavatalaGpuExecLaunchShape {
    uint32_t grid[3], block[3];
    uint32_t shared_bytes;
} NavatalaGpuExecLaunchShape;
/* Primitive receipt v1. command_sha256 binds the admitted authority, device,
 * lifetime, lowering, geometry, occurrence and ordered buffer IDs/ranges, not
 * device-buffer contents. Typed launches also bind scalar kinds and values.
 * Completion is updated by queue_poll. Finite status
 * is NOT_ATTESTED (0): a primitive launch never substitutes for a node gate. */
typedef struct NavatalaGpuExecLaunchReceipt {
    uint32_t version, lowering, finite_status;
    NavatalaGpuExecCompletion completion;
    NavatalaGpuExecLifetime lifetime;
    NavatalaGpuExecId occurrence, queue, program;
    NavatalaGpuExecIdentity device;
    char authority_sha256[65], artifact_sha256[65], abi_sha256[65];
    char build_record_sha256[65], projection_sha256[65], command_sha256[65];
} NavatalaGpuExecLaunchReceipt;

NavatalaErrorCode navatala_gpu_exec_launch(NavatalaGpuExecLifetime life, NavatalaGpuExecId queue,
    NavatalaGpuExecId program, const NavatalaGpuExecLaunchShape* shape,
    const NavatalaGpuExecBinding* bindings, size_t count, NavatalaGpuExecId* receipt) NAVATALA_GPU_EXEC_NOEXCEPT;
NavatalaErrorCode navatala_gpu_exec_launch_typed(NavatalaGpuExecLifetime life, NavatalaGpuExecId queue,
    NavatalaGpuExecId program, const NavatalaGpuExecLaunchShape* shape,
    const NavatalaGpuExecValueBinding* bindings, size_t count, NavatalaGpuExecId* receipt) NAVATALA_GPU_EXEC_NOEXCEPT;
NavatalaErrorCode navatala_gpu_exec_launch_receipt(NavatalaGpuExecLifetime life, NavatalaGpuExecId receipt,
    NavatalaGpuExecLaunchReceipt* output) NAVATALA_GPU_EXEC_NOEXCEPT;
NavatalaErrorCode navatala_gpu_exec_launch_release(NavatalaGpuExecLifetime life,
    NavatalaGpuExecId receipt) NAVATALA_GPU_EXEC_NOEXCEPT;

typedef enum NavatalaGpuExecGraphKind {
    NAVATALA_GPU_EXEC_GRAPH_KERNEL = 0,
    NAVATALA_GPU_EXEC_GRAPH_FILL = 1,
    NAVATALA_GPU_EXEC_GRAPH_COPY = 2,
    NAVATALA_GPU_EXEC_GRAPH_BOUNDED_IF = 3
} NavatalaGpuExecGraphKind;
typedef struct NavatalaGpuExecGraphResource { uint64_t coordinate, bytes; } NavatalaGpuExecGraphResource;
typedef struct NavatalaGpuExecGraphBinding { uint64_t resource, offset, bytes; } NavatalaGpuExecGraphBinding;
typedef struct NavatalaGpuExecGraphNode {
    uint32_t kind;
    const size_t* predecessors;
    size_t predecessor_count;
    NavatalaGpuExecText module;
    NavatalaGpuExecLaunchShape shape;
    const NavatalaGpuExecGraphBinding* bindings;
    size_t binding_count;
} NavatalaGpuExecGraphNode;
typedef struct NavatalaGpuExecGraphDescriptor {
    const NavatalaGpuExecGraphResource* resources;
    size_t resource_count;
    const NavatalaGpuExecGraphNode* nodes;
    size_t node_count;
} NavatalaGpuExecGraphDescriptor;
typedef struct NavatalaGpuExecGraphValue {
    uint64_t coordinate;
    NavatalaGpuExecBinding binding;
} NavatalaGpuExecGraphValue;
/* Non-buffer resource kinds, strictly ordered by descriptor resource ordinal.
 * Missing resources retain Buffer kind. Kinds cannot change on update. */
typedef struct NavatalaGpuExecGraphResourceKind {
    size_t ordinal;
    uint32_t kind;
} NavatalaGpuExecGraphResourceKind;
typedef struct NavatalaGpuExecGraphTypedValue {
    uint64_t coordinate;
    NavatalaGpuExecValueBinding binding;
} NavatalaGpuExecGraphTypedValue;
/* Community graph receipt, explicit lowering 2. Finite status remains NOT_ATTESTED.
 * Package identity is hashed as its UTF-8 identifier, not as a package file.
 * The artifact inventory digest binds each used image ID, artifact and ABI.
 * Topology/value identities and command identity are snapshots for this replay. */
typedef struct NavatalaGpuExecGraphReceipt {
    uint32_t version, lowering, finite_status;
    NavatalaGpuExecCompletion completion;
    NavatalaGpuExecLifetime lifetime;
    NavatalaGpuExecId occurrence, queue, graph;
    NavatalaGpuExecIdentity device;
    char authority_sha256[65], package_identity_sha256[65], build_record_sha256[65], projection_sha256[65];
    char artifact_inventory_sha256[65], topology_sha256[65], values_sha256[65], command_sha256[65];
} NavatalaGpuExecGraphReceipt;
/* Read-only admitted identity for a prospective replay on this queue. No
 * submission, ticket allocation, completion or finite-status attestation.
 * occurrence is zero, command_sha256 is empty, completion is PENDING.
 * Values reflect the last accepted update; callers must re-query after updates.
 * Refusal leaves output untouched. Producer digests do not replace independent
 * package/device/lifetime validation by the trusted embedder. */
NavatalaErrorCode navatala_gpu_exec_graph_identity(NavatalaGpuExecLifetime life,
    NavatalaGpuExecId queue, NavatalaGpuExecId graph, NavatalaGpuExecGraphReceipt* output) NAVATALA_GPU_EXEC_NOEXCEPT;
/* Descriptors and values are copied. Allocation facts come from owned IDs.
 * A changed topology needs a new create/admission, never an update. Each fill
 * value corresponds to one node; non-fill entries must be zero. */
NavatalaErrorCode navatala_gpu_exec_graph_create(NavatalaGpuExecLifetime life, NavatalaGpuExecId admission,
    const NavatalaGpuExecGraphDescriptor* descriptor, const NavatalaGpuExecId* programs, size_t program_count,
    const NavatalaGpuExecGraphValue* values, size_t value_count, const uint8_t* fills, size_t fill_count,
    NavatalaGpuExecId* output) NAVATALA_GPU_EXEC_NOEXCEPT;
NavatalaErrorCode navatala_gpu_exec_graph_update(NavatalaGpuExecLifetime life, NavatalaGpuExecId graph,
    const NavatalaGpuExecGraphValue* values, size_t value_count, const uint8_t* fills, size_t fill_count) NAVATALA_GPU_EXEC_NOEXCEPT;
NavatalaErrorCode navatala_gpu_exec_graph_create_typed(NavatalaGpuExecLifetime life, NavatalaGpuExecId admission,
    const NavatalaGpuExecGraphDescriptor* descriptor,
    const NavatalaGpuExecGraphResourceKind* kinds, size_t kind_count,
    const NavatalaGpuExecId* programs, size_t program_count,
    const NavatalaGpuExecGraphTypedValue* values, size_t value_count,
    const uint8_t* fills, size_t fill_count, NavatalaGpuExecId* output) NAVATALA_GPU_EXEC_NOEXCEPT;
NavatalaErrorCode navatala_gpu_exec_graph_update_typed(NavatalaGpuExecLifetime life, NavatalaGpuExecId graph,
    const NavatalaGpuExecGraphTypedValue* values, size_t value_count,
    const uint8_t* fills, size_t fill_count) NAVATALA_GPU_EXEC_NOEXCEPT;
NavatalaErrorCode navatala_gpu_exec_graph_replay(NavatalaGpuExecLifetime life, NavatalaGpuExecId queue,
    NavatalaGpuExecId graph, NavatalaGpuExecId* receipt) NAVATALA_GPU_EXEC_NOEXCEPT;
NavatalaErrorCode navatala_gpu_exec_graph_receipt(NavatalaGpuExecLifetime life, NavatalaGpuExecId receipt,
    NavatalaGpuExecGraphReceipt* output) NAVATALA_GPU_EXEC_NOEXCEPT;
NavatalaErrorCode navatala_gpu_exec_graph_receipt_release(NavatalaGpuExecLifetime life, NavatalaGpuExecId receipt) NAVATALA_GPU_EXEC_NOEXCEPT;
NavatalaErrorCode navatala_gpu_exec_graph_release(NavatalaGpuExecLifetime life, NavatalaGpuExecId graph) NAVATALA_GPU_EXEC_NOEXCEPT;

/* Admission probes the explicitly selected device but creates no context. */
NavatalaErrorCode navatala_gpu_exec_programs_admit(int ordinal, const NavatalaGpuExecManifest* manifest,
    const NavatalaGpuExecCommunityAuthority* authority,
    NavatalaGpuExecId* output) NAVATALA_GPU_EXEC_NOEXCEPT;
enum {
    NAVATALA_GPU_EXEC_ARGUMENT_BUFFER = 0, NAVATALA_GPU_EXEC_ARGUMENT_U32 = 1,
    NAVATALA_GPU_EXEC_ARGUMENT_U64 = 2, NAVATALA_GPU_EXEC_ARGUMENT_F64 = 3
};
typedef struct NavatalaGpuExecArgumentKind {
    uint64_t image_ordinal, argument_ordinal;
    uint32_t kind;
} NavatalaGpuExecArgumentKind;
/* Strictly ordered list of non-buffer kinds from the verified manifest.
 * Recipe arguments are reserved here. Set recipes to NULL and recipe_count to 0. */
NavatalaErrorCode navatala_gpu_exec_programs_admit_typed(int ordinal, const NavatalaGpuExecManifest* manifest,
    const NavatalaGpuExecCommunityAuthority* authority,
    const NavatalaGpuExecText* recipes, size_t recipe_count,
    const NavatalaGpuExecArgumentKind* kinds, size_t kind_count, NavatalaGpuExecId* output) NAVATALA_GPU_EXEC_NOEXCEPT;
/* HIP requires one inspection row per HSACO, in manifest order.
 * The recorded wavefront width must match the target architecture. */
typedef struct NavatalaGpuExecHipImage {
    uint64_t image_ordinal;
    uint32_t bundle_absent, single_target, wavefront_size;
} NavatalaGpuExecHipImage;
NavatalaErrorCode navatala_gpu_exec_programs_admit_hip(int ordinal, const NavatalaGpuExecManifest* manifest,
    const NavatalaGpuExecCommunityAuthority* authority,
    const NavatalaGpuExecText* recipes, size_t recipe_count,
    const NavatalaGpuExecArgumentKind* kinds, size_t kind_count,
    const NavatalaGpuExecHipImage* hip_images, size_t hip_image_count,
    NavatalaGpuExecId* output) NAVATALA_GPU_EXEC_NOEXCEPT;
NavatalaErrorCode navatala_gpu_exec_programs_release(NavatalaGpuExecId admission) NAVATALA_GPU_EXEC_NOEXCEPT;
NavatalaErrorCode navatala_gpu_exec_program_load(NavatalaGpuExecLifetime life, NavatalaGpuExecId admission,
    NavatalaGpuExecText image_id, uint32_t kind, const void* bytes, size_t count,
    NavatalaGpuExecId* output) NAVATALA_GPU_EXEC_NOEXCEPT;
NavatalaErrorCode navatala_gpu_exec_program_release(NavatalaGpuExecLifetime life, NavatalaGpuExecId program) NAVATALA_GPU_EXEC_NOEXCEPT;

NavatalaErrorCode navatala_gpu_exec_device_identity(int ordinal, NavatalaGpuExecIdentity* output) NAVATALA_GPU_EXEC_NOEXCEPT;
NavatalaErrorCode navatala_gpu_exec_context_create(int ordinal, const NavatalaGpuExecIdentity* expected,
    uint64_t session, uint64_t epoch, NavatalaGpuExecId* output) NAVATALA_GPU_EXEC_NOEXCEPT;
/* Release is nonblocking; live children/pending work refuse with TIMEOUT.
 * Quarantine refuses with GPU_ERROR and is not cleared by release. */
NavatalaErrorCode navatala_gpu_exec_context_release(NavatalaGpuExecLifetime life) NAVATALA_GPU_EXEC_NOEXCEPT;

/* Optional per-context retirement. Configure before any queue submission.
 * Use the admitted schedule's command and transient-handle counts as ceilings.
 * Upload/copy/fill count as commands, as do download, launch, and graph replay.
 * A command or handle limit refusal leaves the queue and outputs unchanged.
 * Explicit handle release lowers live_handles but only a cut reopens its slot. */
typedef struct NavatalaGpuExecEpochProtocol {
    size_t max_commands;
    size_t max_handles;
} NavatalaGpuExecEpochProtocol;
typedef struct NavatalaGpuExecEpochStats {
    uint64_t commit_epoch; /* Starts at 1, distinct from the context lifetime. */
    size_t commands;
    size_t live_handles;
    size_t peak_live_handles;
    size_t handle_capacity;
} NavatalaGpuExecEpochStats;
NavatalaErrorCode navatala_gpu_exec_epoch_configure(NavatalaGpuExecLifetime life,
    const NavatalaGpuExecEpochProtocol* protocol) NAVATALA_GPU_EXEC_NOEXCEPT;
NavatalaErrorCode navatala_gpu_exec_epoch_stats(NavatalaGpuExecLifetime life,
    NavatalaGpuExecEpochStats* stats) NAVATALA_GPU_EXEC_NOEXCEPT;
/* Cut only after polling every participating queue to quiescence. Read or
 * export needed receipts before cutting. The cut retires launch/graph receipts
 * and downloads. Buffers and executable graphs stay live.
 * It neither accepts results nor changes device state or lifetime identity. */
NavatalaErrorCode navatala_gpu_exec_epoch_commit(NavatalaGpuExecLifetime life,
    uint64_t expected_epoch) NAVATALA_GPU_EXEC_NOEXCEPT;

NavatalaErrorCode navatala_gpu_exec_buffer_allocate(NavatalaGpuExecLifetime life, size_t bytes,
    NavatalaGpuExecId* output) NAVATALA_GPU_EXEC_NOEXCEPT;
NavatalaErrorCode navatala_gpu_exec_buffer_release(NavatalaGpuExecLifetime life, NavatalaGpuExecId buffer) NAVATALA_GPU_EXEC_NOEXCEPT;
NavatalaErrorCode navatala_gpu_exec_queue_create(NavatalaGpuExecLifetime life, NavatalaGpuExecId* output) NAVATALA_GPU_EXEC_NOEXCEPT;
NavatalaErrorCode navatala_gpu_exec_queue_release(NavatalaGpuExecLifetime life, NavatalaGpuExecId queue) NAVATALA_GPU_EXEC_NOEXCEPT;
NavatalaErrorCode navatala_gpu_exec_queue_poll(NavatalaGpuExecLifetime life, NavatalaGpuExecId queue,
    NavatalaGpuExecCompletion* output) NAVATALA_GPU_EXEC_NOEXCEPT;
NavatalaErrorCode navatala_gpu_exec_queue_cancel(NavatalaGpuExecLifetime life, NavatalaGpuExecId queue) NAVATALA_GPU_EXEC_NOEXCEPT;
NavatalaErrorCode navatala_gpu_exec_memset(NavatalaGpuExecLifetime life, NavatalaGpuExecId queue,
    NavatalaGpuExecId buffer, size_t offset, size_t bytes, uint8_t value) NAVATALA_GPU_EXEC_NOEXCEPT;
NavatalaErrorCode navatala_gpu_exec_copy(NavatalaGpuExecLifetime life, NavatalaGpuExecId queue,
    NavatalaGpuExecId source, size_t source_offset, NavatalaGpuExecId destination,
    size_t destination_offset, size_t bytes) NAVATALA_GPU_EXEC_NOEXCEPT;
NavatalaErrorCode navatala_gpu_exec_upload(NavatalaGpuExecLifetime life, NavatalaGpuExecId queue,
    NavatalaGpuExecId destination, size_t offset, const void* bytes, size_t count) NAVATALA_GPU_EXEC_NOEXCEPT;
NavatalaErrorCode navatala_gpu_exec_download(NavatalaGpuExecLifetime life, NavatalaGpuExecId queue,
    NavatalaGpuExecId source, size_t offset, size_t count, NavatalaGpuExecId* output) NAVATALA_GPU_EXEC_NOEXCEPT;
/* Read requires successful completion and exactly the admitted byte extent.
 * A pending or cancelled download never exposes its staging buffer. */
NavatalaErrorCode navatala_gpu_exec_download_read(NavatalaGpuExecLifetime life, NavatalaGpuExecId download,
    void* output, size_t bytes) NAVATALA_GPU_EXEC_NOEXCEPT;
NavatalaErrorCode navatala_gpu_exec_download_release(NavatalaGpuExecLifetime life, NavatalaGpuExecId download) NAVATALA_GPU_EXEC_NOEXCEPT;

/* Community typed value transport. Buffer, U32 and U64 retain their
 * existing numeric kinds and ABI 15 layouts. */
enum {
    NAVATALA_GPU_EXEC_ARGUMENT_F64_V16 = 3,
    NAVATALA_GPU_EXEC_ARGUMENT_AGGREGATE_V16 = 4
};

/* Non-buffer rows, strictly ordered by image/argument ordinal. Layout is
 * empty for U32/U64/F64 and required for one of the three generated aggregate
 * layouts. Width/alignment remain in the corresponding sealed argument. */
typedef struct NavatalaGpuExecArgumentKindV16 {
    uint64_t image_ordinal, argument_ordinal;
    uint32_t kind;
    NavatalaGpuExecText layout_sha256;
} NavatalaGpuExecArgumentKindV16;
/* Non-buffer rows ordered by descriptor resource ordinal. Omitted resources
 * retain Buffer kind. Layout follows the argument-row rule above. */
typedef struct NavatalaGpuExecGraphResourceKindV16 {
    size_t ordinal;
    uint32_t kind;
    NavatalaGpuExecText layout_sha256;
} NavatalaGpuExecGraphResourceKindV16;

/* Buffers use the unchanged binding with null value_bytes, zero byte_count
 * and empty layout. Values require a zero buffer binding and exact canonical
 * little-endian host bytes: U32=4, U64/F64=8, aggregates=112 or 288 under the
 * admitted layout digest; scalar layout is empty. An implementing runtime
 * copies bytes before return and never retains the caller pointer. Snapshots
 * survive through the admitted completion cut, including cancellation, query
 * errors and quarantine. No arbitrary-size aggregate transport is admitted. */
typedef struct NavatalaGpuExecValueBindingV16 {
    NavatalaGpuExecBinding binding;
    uint32_t kind;
    const uint8_t* value_bytes;
    size_t byte_count;
    NavatalaGpuExecText layout_sha256;
} NavatalaGpuExecValueBindingV16;
typedef struct NavatalaGpuExecGraphTypedValueV16 {
    uint64_t coordinate;
    NavatalaGpuExecValueBindingV16 binding;
} NavatalaGpuExecGraphTypedValueV16;

/* Supply the verified Community manifest SHA-256. Recipe inputs are
 * reserved. Unsupported backends leave outputs untouched. */
NavatalaErrorCode navatala_gpu_exec_programs_admit_hip_v16(int ordinal,
    const NavatalaGpuExecManifest* manifest, const NavatalaGpuExecCommunityAuthority* authority,
    const NavatalaGpuExecText* recipes, size_t recipe_count,
    const NavatalaGpuExecArgumentKindV16* kinds, size_t kind_count,
    const NavatalaGpuExecHipImage* hip_images, size_t hip_image_count,
    NavatalaGpuExecId* output) NAVATALA_GPU_EXEC_NOEXCEPT;

NavatalaErrorCode navatala_gpu_exec_programs_admit_typed_v16(int ordinal,
    const NavatalaGpuExecManifest* manifest, const NavatalaGpuExecCommunityAuthority* authority,
    const NavatalaGpuExecText* recipes, size_t recipe_count,
    const NavatalaGpuExecArgumentKindV16* kinds, size_t kind_count,
    NavatalaGpuExecId* output) NAVATALA_GPU_EXEC_NOEXCEPT;
NavatalaErrorCode navatala_gpu_exec_launch_typed_v16(NavatalaGpuExecLifetime life,
    NavatalaGpuExecId queue, NavatalaGpuExecId program, const NavatalaGpuExecLaunchShape* shape,
    const NavatalaGpuExecValueBindingV16* bindings, size_t count,
    NavatalaGpuExecId* receipt) NAVATALA_GPU_EXEC_NOEXCEPT;
NavatalaErrorCode navatala_gpu_exec_graph_create_typed_v16(NavatalaGpuExecLifetime life,
    NavatalaGpuExecId admission, const NavatalaGpuExecGraphDescriptor* descriptor,
    const NavatalaGpuExecGraphResourceKindV16* kinds, size_t kind_count,
    const NavatalaGpuExecId* programs, size_t program_count,
    const NavatalaGpuExecGraphTypedValueV16* values, size_t value_count,
    const uint8_t* fills, size_t fill_count, NavatalaGpuExecId* output) NAVATALA_GPU_EXEC_NOEXCEPT;
NavatalaErrorCode navatala_gpu_exec_graph_update_typed_v16(NavatalaGpuExecLifetime life,
    NavatalaGpuExecId graph, const NavatalaGpuExecGraphTypedValueV16* values, size_t value_count,
    const uint8_t* fills, size_t fill_count) NAVATALA_GPU_EXEC_NOEXCEPT;
/* Admitted graph IDs use the existing replay, identity, receipt and release
 * calls. Updates cannot change topology/kinds/layout or run while pending. */

/* A HIP graph with immutable bindings and a terminal readback of 1–16
 * bytes from a bound buffer resource. Replay uses the normal graph API and
 * charges one graph and one download against the current commit epoch. */
NavatalaErrorCode navatala_gpu_exec_graph_create_with_readback_v1(
    NavatalaGpuExecLifetime life, NavatalaGpuExecId admission,
    const NavatalaGpuExecGraphDescriptor* descriptor,
    const NavatalaGpuExecId* programs, size_t program_count,
    const NavatalaGpuExecGraphValue* values, size_t value_count,
    const uint8_t* fills, size_t fill_count, const NavatalaGpuExecGraphBinding* readback,
    NavatalaGpuExecId* output) NAVATALA_GPU_EXEC_NOEXCEPT;

/* After the queue fence completes, reads the immutable bytes for this replay.
 * Count must equal the recorded readback width. Refusal leaves output untouched. */
NavatalaErrorCode navatala_gpu_exec_graph_readback_v1(NavatalaGpuExecLifetime life,
    NavatalaGpuExecId graph_receipt, void* output, size_t byte_count) NAVATALA_GPU_EXEC_NOEXCEPT;

/* Queue completion markers on HIP. */
NavatalaErrorCode navatala_gpu_exec_marker_record_v17(
    NavatalaGpuExecLifetime life, NavatalaGpuExecId queue,
    NavatalaGpuExecId* marker) NAVATALA_GPU_EXEC_NOEXCEPT;
NavatalaErrorCode navatala_gpu_exec_marker_query_v17(
    NavatalaGpuExecLifetime life, NavatalaGpuExecId marker,
    NavatalaGpuExecCompletion* completion) NAVATALA_GPU_EXEC_NOEXCEPT;
NavatalaErrorCode navatala_gpu_exec_marker_release_v17(
    NavatalaGpuExecLifetime life, NavatalaGpuExecId marker) NAVATALA_GPU_EXEC_NOEXCEPT;

#ifdef __cplusplus
}
#endif
#endif
